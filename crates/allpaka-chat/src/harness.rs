//! Editable agent harness: the files around the model that shape a turn.
//!
//! A harness is a flat map from a relative path to text (the Harness² "tree").
//! Four always-on files are composed into the system prompt; skills are named
//! there and loaded on demand; subagents run as delegated turns; scripts run
//! through the command plugin; `hooks.json` adds reminders inside the tool
//! loop. An empty tree changes nothing, so a project without a harness keeps
//! today's prompt byte for byte.
//!
//! Trees are content addressed under `<data>/harness/trees/<sha256>.json`;
//! unique revision records live under `harness/revisions/`, and
//! `harness/active.state` maps each project to the revision its turns use.

use crate::{error, ApiResult, App};
use anyhow::{bail, Context, Result};
use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

pub type Tree = BTreeMap<String, String>;

pub const SYSTEM: &str = "system.md";
pub const GUARDRAILS: &str = "guardrails.md";
pub const MEMORY: &str = "memory.md";
pub const TOOL_GUIDANCE: &str = "tool_guidance.md";
pub const HOOKS: &str = "hooks.json";
pub const ALWAYS_ON: [&str; 4] = [SYSTEM, GUARDRAILS, MEMORY, TOOL_GUIDANCE];
/// Combined size of the always-on files, the cost paid on every request.
pub const ALWAYS_ON_CAP: usize = 24_000;
const MAX_FILE_BYTES: usize = 64_000;
const MAX_FILES: usize = 128;
const MAX_TREE_BYTES: usize = 512_000;
const MAX_HOOKS: usize = 16;

/// What a path is on the harness surface. Anything else is rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    AlwaysOn,
    Skill(String),
    SkillScript(String),
    Subagent(String),
    Script,
    Hooks,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
}
fn valid_file_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 80
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

pub fn classify(path: &str) -> Option<Kind> {
    if ALWAYS_ON.contains(&path) {
        return Some(Kind::AlwaysOn);
    }
    if path == HOOKS {
        return Some(Kind::Hooks);
    }
    let parts: Vec<&str> = path.split('/').collect();
    match parts.as_slice() {
        ["skills", name, "SKILL.md"] if valid_name(name) => Some(Kind::Skill((*name).into())),
        ["skills", name, "scripts", file] if valid_name(name) && is_script(file) => {
            Some(Kind::SkillScript((*name).into()))
        }
        ["subagents", name, "AGENT.md"] if valid_name(name) => Some(Kind::Subagent((*name).into())),
        ["scripts", file] if is_script(file) => Some(Kind::Script),
        _ => None,
    }
}
fn is_script(file: &str) -> bool {
    valid_file_name(file) && (file.ends_with(".sh") || file.ends_with(".py"))
}

/// Split `---` YAML-style frontmatter of flat `key: value` lines from a body.
pub fn frontmatter(text: &str) -> (BTreeMap<String, String>, &str) {
    let mut fields = BTreeMap::new();
    let Some(rest) = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"))
    else {
        return (fields, text);
    };
    let Some(end) = rest.find("\n---") else {
        return (fields, text);
    };
    for line in rest[..end].lines() {
        if let Some((key, value)) = line.split_once(':') {
            let value = value.trim().trim_matches('"').trim_matches('\'');
            fields.insert(key.trim().to_string(), value.to_string());
        }
    }
    let body = &rest[end + 4..];
    let body = body.strip_prefix('\n').unwrap_or(body);
    (
        fields,
        body.trim_start_matches('\r').trim_start_matches('\n'),
    )
}

/// Text that is only HTML comments and whitespace renders to nothing, so
/// placeholder files cost no prompt.
pub fn meaningful(text: &str) -> &str {
    let mut rest = text.trim();
    while let Some(after) = rest.strip_prefix("<!--") {
        match after.find("-->") {
            Some(end) => rest = after[end + 3..].trim(),
            None => return "",
        }
    }
    if rest.is_empty() {
        ""
    } else {
        text.trim()
    }
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub description: String,
}

pub fn skills(tree: &Tree) -> Vec<Entry> {
    tree.iter()
        .filter_map(|(path, text)| match classify(path) {
            Some(Kind::Skill(name)) => Some(Entry {
                description: frontmatter(text)
                    .0
                    .remove("description")
                    .unwrap_or_default(),
                name,
            }),
            _ => None,
        })
        .collect()
}
#[derive(Clone, Debug, Serialize)]
pub struct Subagent {
    pub name: String,
    pub description: String,
    pub writes: bool,
    pub prompt: String,
}
pub fn subagents(tree: &Tree) -> Vec<Subagent> {
    tree.iter()
        .filter_map(|(path, text)| match classify(path) {
            Some(Kind::Subagent(name)) => {
                let (mut fields, body) = frontmatter(text);
                Some(Subagent {
                    name,
                    description: fields.remove("description").unwrap_or_default(),
                    writes: fields.get("writes").is_some_and(|v| v == "true"),
                    prompt: body.to_string(),
                })
            }
            _ => None,
        })
        .collect()
}
/// Runnable scripts with the first comment or docstring line as a summary.
pub fn scripts(tree: &Tree) -> Vec<Entry> {
    tree.iter()
        .filter(|(path, _)| matches!(classify(path), Some(Kind::Script | Kind::SkillScript(_))))
        .map(|(path, text)| Entry {
            name: path.clone(),
            description: text
                .lines()
                .map(|l| {
                    l.trim()
                        .trim_start_matches("#!")
                        .trim_start_matches('#')
                        .trim_matches('"')
                        .trim()
                })
                .find(|l| !l.is_empty() && !l.starts_with("/usr/") && !l.starts_with("/bin/"))
                .unwrap_or("")
                .chars()
                .take(160)
                .collect(),
        })
        .collect()
}

#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Hook {
    /// Tool name, or a prefix ending in `*`. Empty matches every tool.
    #[serde(default)]
    pub matcher: String,
    /// Only when the raw JSON arguments contain this text.
    #[serde(default)]
    pub args_contains: Option<String>,
    /// post_tool, stop: text added for the model.
    #[serde(default)]
    pub inject: Option<String>,
    /// pre_tool: a non-zero exit blocks the call with its output as the
    /// reason. post_tool, stop: stdout is added for the model.
    #[serde(default)]
    pub command: Option<String>,
    /// pre_tool: refuse the call with this reason.
    #[serde(default)]
    pub block: Option<String>,
    /// post_tool: keep at most this many characters of the tool result.
    #[serde(default)]
    pub max_output: Option<usize>,
    /// post_tool: a program that reads the tool result on stdin and whose
    /// stdout replaces it (code acting in the loop, like a Harness² plugin).
    #[serde(default)]
    pub transform: Option<String>,
}
/// Hooks act inside the tool loop, where prose cannot be skipped:
/// `pre_tool` before a call runs, `post_tool` on its result, `stop` once
/// before the agent finishes.
#[derive(Clone, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Hooks {
    #[serde(default)]
    pub pre_tool: Vec<Hook>,
    #[serde(default)]
    pub post_tool: Vec<Hook>,
    #[serde(default)]
    pub stop: Vec<Hook>,
}
impl Hook {
    pub fn matches(&self, tool: &str, args: &str) -> bool {
        let name = match self.matcher.strip_suffix('*') {
            _ if self.matcher.is_empty() => true,
            Some(prefix) => tool.starts_with(prefix),
            None => tool == self.matcher,
        };
        name && self
            .args_contains
            .as_deref()
            .is_none_or(|text| args.contains(text))
    }
}
fn present(value: &Option<String>) -> bool {
    value.as_deref().is_some_and(|s| !s.trim().is_empty())
}
pub fn hooks(tree: &Tree) -> Result<Hooks> {
    let text = match tree.get(HOOKS) {
        None => return Ok(Hooks::default()),
        Some(text) if text.trim().is_empty() => return Ok(Hooks::default()),
        Some(text) => text,
    };
    let hooks: Hooks = serde_json::from_value(crate::strict_json::parse(text)?)
        .context("hooks.json must be {\"pre_tool\":[…],\"post_tool\":[…],\"stop\":[…]}")?;
    let events: [(&str, &[Hook], &[&str]); 3] = [
        ("pre_tool", &hooks.pre_tool, &["block", "command"]),
        (
            "post_tool",
            &hooks.post_tool,
            &["inject", "command", "max_output", "transform"],
        ),
        ("stop", &hooks.stop, &["inject", "command"]),
    ];
    for (event, list, allowed) in events {
        for hook in list {
            let set: Vec<&str> = [
                ("inject", present(&hook.inject)),
                ("command", present(&hook.command)),
                ("block", present(&hook.block)),
                ("max_output", hook.max_output.is_some()),
                ("transform", present(&hook.transform)),
            ]
            .into_iter()
            .filter(|(_, on)| *on)
            .map(|(name, _)| name)
            .collect();
            if set.len() != 1 || !allowed.contains(&set[0]) {
                bail!(
                    "Each {event} hook needs exactly one of {}",
                    allowed.join(", ")
                );
            }
            if hook
                .max_output
                .is_some_and(|n| !(200..=131072).contains(&n))
            {
                bail!("max_output must be between 200 and 131072");
            }
            if hook.matcher.len() > 80
                || hook
                    .args_contains
                    .as_ref()
                    .is_some_and(|s| s.is_empty() || s.len() > 200)
                || hook.inject.as_ref().is_some_and(|s| s.len() > 2000)
                || hook.block.as_ref().is_some_and(|s| s.len() > 2000)
                || hook.command.as_ref().is_some_and(|s| s.len() > 1000)
                || hook.transform.as_ref().is_some_and(|s| s.len() > 1000)
            {
                bail!("Hook text exceeds bounds");
            }
        }
    }
    if hooks.pre_tool.len() + hooks.post_tool.len() + hooks.stop.len() > MAX_HOOKS {
        bail!("At most {MAX_HOOKS} hooks");
    }
    Ok(hooks)
}

/// Keep the head and the tail of a tool result, as a post_tool hook asks.
pub fn trim_output(text: &str, limit: usize) -> String {
    let count = text.chars().count();
    if count <= limit {
        return text.to_string();
    }
    let head: String = text.chars().take(limit * 3 / 4).collect();
    let tail: String = text.chars().skip(count - limit / 4).collect();
    format!(
        "{head}\n… [harness hook trimmed {} characters] …\n{tail}",
        count - limit
    )
}

fn always_on_text(tree: &Tree) -> String {
    ALWAYS_ON
        .iter()
        .filter_map(|f| tree.get(*f))
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join("\n")
}
pub fn always_on_chars(tree: &Tree) -> usize {
    ALWAYS_ON
        .iter()
        .filter_map(|f| tree.get(*f))
        .map(|t| meaningful(t).chars().count())
        .sum()
}

/// Append a trigger line to the guardrails for every skill that the
/// always-on text never names; an unnamed skill would never be loaded.
pub fn autotrigger(tree: &Tree) -> Tree {
    let mut out = tree.clone();
    let text = always_on_text(tree);
    let mut lines = vec![];
    for skill in skills(tree) {
        if !text.contains(&format!("`{}`", skill.name)) {
            let when = skill.description.trim_end_matches('.');
            lines.push(format!("- When {when}, load the `{}` skill.", skill.name));
        }
    }
    if !lines.is_empty() {
        let guard = out.entry(GUARDRAILS.into()).or_default();
        if !guard.is_empty() && !guard.ends_with('\n') {
            guard.push('\n');
        }
        guard.push_str(&lines.join("\n"));
        guard.push('\n');
    }
    out
}

/// Every reason the tree cannot be used. Empty means valid.
pub fn validate(tree: &Tree) -> Vec<String> {
    let mut errors = vec![];
    if tree.len() > MAX_FILES {
        errors.push(format!("At most {MAX_FILES} files"));
    }
    if tree.iter().map(|(p, t)| p.len() + t.len()).sum::<usize>() > MAX_TREE_BYTES {
        errors.push(format!("Harness exceeds {MAX_TREE_BYTES} bytes"));
    }
    for (path, text) in tree {
        if classify(path).is_none() {
            errors.push(format!("{path}: not a harness path (always-on files, skills/<name>/SKILL.md, skills/<name>/scripts/*, subagents/<name>/AGENT.md, scripts/*.sh|py, hooks.json)"));
        }
        if text.len() > MAX_FILE_BYTES {
            errors.push(format!("{path}: exceeds {MAX_FILE_BYTES} bytes"));
        }
        if text.contains('\0') {
            errors.push(format!("{path}: contains NUL"));
        }
    }
    let cost = always_on_chars(tree);
    if cost > ALWAYS_ON_CAP {
        errors.push(format!(
            "Always-on text is {cost} characters; the cap is {ALWAYS_ON_CAP}. Move procedure into skills."
        ));
    }
    let named = always_on_text(tree);
    for (path, text) in tree {
        match classify(path) {
            Some(Kind::Skill(dir)) => {
                let fields = frontmatter(text).0;
                if fields.get("name") != Some(&dir) {
                    errors.push(format!("{path}: frontmatter name must be `{dir}`"));
                }
                if fields
                    .get("description")
                    .is_none_or(|d| d.trim().is_empty())
                {
                    errors.push(format!("{path}: frontmatter needs a description"));
                }
                if !named.contains(&format!("`{dir}`")) {
                    errors.push(format!(
                        "{path}: no always-on text names `{dir}`, so it would never be loaded"
                    ));
                }
            }
            Some(Kind::SkillScript(dir))
                if !tree.contains_key(&format!("skills/{dir}/SKILL.md")) =>
            {
                errors.push(format!("{path}: script of a missing skill"));
            }
            Some(Kind::Subagent(_)) => {
                let (fields, body) = frontmatter(text);
                if fields
                    .get("description")
                    .is_none_or(|d| d.trim().is_empty())
                {
                    errors.push(format!("{path}: frontmatter needs a description"));
                }
                if fields
                    .get("writes")
                    .is_some_and(|w| w != "true" && w != "false")
                {
                    errors.push(format!("{path}: writes must be true or false"));
                }
                if body.trim().is_empty() {
                    errors.push(format!("{path}: subagent prompt is empty"));
                }
            }
            _ => {}
        }
    }
    if let Err(e) = hooks(tree) {
        errors.push(format!("{HOOKS}: {e:#}"));
    }
    // A reference to a script that is not shipped sends the agent to a dead end.
    for (path, text) in tree {
        if !matches!(classify(path), Some(Kind::AlwaysOn | Kind::Skill(_))) {
            continue;
        }
        for reference in script_references(text) {
            if !tree.contains_key(&reference) {
                errors.push(format!(
                    "{path}: references {reference}, which is not in the harness"
                ));
            }
        }
    }
    errors
}
fn script_references(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for word in text.split(|c: char| c.is_whitespace() || matches!(c, '`' | '(' | ')' | '"' | '\''))
    {
        let word = word.trim_end_matches(['.', ',', ';', ':']);
        if (word.starts_with("scripts/")
            || (word.starts_with("skills/") && word.contains("/scripts/")))
            && (word.ends_with(".sh") || word.ends_with(".py"))
        {
            out.insert(word.to_string());
        }
    }
    out
}

/// The harness part of the system prompt. Empty for an empty or
/// placeholder-only tree. `dynamic` lists skills and subagents; executors
/// without `load_skill`/`delegate` (Swarm members) leave it off.
pub fn compose_system(tree: &Tree, dynamic: bool, scripts_runnable: bool) -> String {
    let mut parts = vec![];
    let section = |file: &str, title: Option<&str>| -> Option<String> {
        let text = meaningful(tree.get(file)?);
        (!text.is_empty()).then(|| match title {
            Some(title) => format!("# {title}\n{text}"),
            None => text.to_string(),
        })
    };
    parts.extend(section(SYSTEM, None));
    parts.extend(section(GUARDRAILS, Some("Operating guardrails")));
    parts.extend(section(TOOL_GUIDANCE, Some("Tool guidance")));
    parts.extend(section(MEMORY, Some("Long-term memory")));
    if dynamic {
        let skills = skills(tree);
        if !skills.is_empty() {
            parts.push(format!(
                "# Available skills (load the full text with load_skill before following one)\n{}",
                skills
                    .iter()
                    .map(|s| format!("- {}: {}", s.name, s.description))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
        let agents = subagents(tree);
        if !agents.is_empty() {
            parts.push(format!(
                "# Available subagents (hand a self-contained task to one with delegate)\n{}",
                agents
                    .iter()
                    .map(|a| format!("- {}: {}", a.name, a.description))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
    }
    if scripts_runnable {
        let scripts = scripts(tree);
        if !scripts.is_empty() {
            parts.push(format!(
                "# Helper scripts (run with run_script)\n{}",
                scripts
                    .iter()
                    .map(|s| format!("- {}: {}", s.name, s.description))
                    .collect::<Vec<_>>()
                    .join("\n")
            ));
        }
    }
    parts.join("\n\n")
}

pub fn fingerprint(tree: &Tree) -> String {
    let mut hasher = Sha256::new();
    for (path, text) in tree {
        hasher.update((path.len() as u64).to_le_bytes());
        hasher.update(path.as_bytes());
        hasher.update((text.len() as u64).to_le_bytes());
        hasher.update(text.as_bytes());
    }
    crate::evaluation::hex_sha256(hasher)
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Diff {
    pub added: Vec<String>,
    pub removed: Vec<String>,
    pub modified: Vec<String>,
    /// Unified-style text for display and as proposer evidence.
    pub text: String,
}
pub fn diff(from: &Tree, to: &Tree) -> Diff {
    let mut out = Diff::default();
    let paths: BTreeSet<&String> = from.keys().chain(to.keys()).collect();
    for path in paths {
        let (a, b) = (from.get(path), to.get(path));
        match (a, b) {
            (None, Some(b)) => {
                out.added.push(path.clone());
                out.text.push_str(&format!("+++ {path} (added)\n"));
                for line in b.lines() {
                    out.text.push_str(&format!("+{line}\n"));
                }
            }
            (Some(a), None) => {
                out.removed.push(path.clone());
                out.text.push_str(&format!("--- {path} (removed)\n"));
                for line in a.lines() {
                    out.text.push_str(&format!("-{line}\n"));
                }
            }
            (Some(a), Some(b)) if a != b => {
                out.modified.push(path.clone());
                out.text.push_str(&format!("*** {path}\n"));
                out.text.push_str(&line_diff(a, b));
            }
            _ => {}
        }
    }
    out
}
/// LCS line diff; falls back to replace-all when the table would be large.
pub(crate) fn line_diff(a: &str, b: &str) -> String {
    let a: Vec<&str> = a.lines().collect();
    let b: Vec<&str> = b.lines().collect();
    let mut out = String::new();
    if a.len().saturating_mul(b.len()) > 4_000_000 {
        a.iter().for_each(|l| out.push_str(&format!("-{l}\n")));
        b.iter().for_each(|l| out.push_str(&format!("+{l}\n")));
        return out;
    }
    let mut table = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in (0..a.len()).rev() {
        for j in (0..b.len()).rev() {
            table[i][j] = if a[i] == b[j] {
                table[i + 1][j + 1] + 1
            } else {
                table[i + 1][j].max(table[i][j + 1])
            };
        }
    }
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if i < a.len() && j < b.len() && a[i] == b[j] {
            out.push_str(&format!(" {}\n", a[i]));
            i += 1;
            j += 1;
        } else if i < a.len() && (j == b.len() || table[i + 1][j] >= table[i][j + 1]) {
            out.push_str(&format!("-{}\n", a[i]));
            i += 1;
        } else {
            out.push_str(&format!("+{}\n", b[j]));
            j += 1;
        }
    }
    out
}

/// Mean pairwise line-Jaccard similarity: 1.0 means the trees collapsed into
/// one harness, lower means the candidates explored different edits.
pub fn similarity(trees: &[&Tree]) -> Option<f64> {
    let sets: Vec<BTreeSet<String>> = trees
        .iter()
        .map(|tree| {
            tree.iter()
                .flat_map(|(p, t)| t.lines().map(move |l| format!("{p}\0{}", l.trim())))
                .filter(|l| !l.ends_with('\0'))
                .collect()
        })
        .collect();
    let mut total = 0.0;
    let mut pairs = 0;
    for i in 0..sets.len() {
        for j in i + 1..sets.len() {
            let union = sets[i].union(&sets[j]).count();
            let shared = sets[i].intersection(&sets[j]).count();
            total += if union == 0 {
                1.0
            } else {
                shared as f64 / union as f64
            };
            pairs += 1;
        }
    }
    if pairs > 0 {
        Some(total / pairs as f64)
    } else {
        None
    }
}

/// Merge skills checked into the project's own roots under
/// `.agents/skills/<name>/SKILL.md` (plus `scripts/*.sh|py` next to it), the
/// layout Codex and other agents share. A skill already in the harness wins;
/// invalid names, oversized files and remote (SSH) roots are skipped, and the
/// harness size limits still bound what gets added.
pub fn merge_workspace_skills<'a>(
    tree: &mut Tree,
    roots: impl IntoIterator<Item = &'a std::path::Path>,
) {
    let mut files = tree.len();
    let mut bytes: usize = tree.values().map(String::len).sum();
    let mut add = |tree: &mut Tree, key: String, path: &std::path::Path| -> bool {
        let Ok(meta) = std::fs::metadata(path) else {
            return false;
        };
        if !meta.is_file() || meta.len() as usize > MAX_FILE_BYTES {
            return false;
        }
        let Ok(text) = std::fs::read_to_string(path) else {
            return false;
        };
        if files >= MAX_FILES || bytes + text.len() > MAX_TREE_BYTES {
            return false;
        }
        files += 1;
        bytes += text.len();
        tree.insert(key, text);
        true
    };
    for root in roots {
        let Ok(dirs) = std::fs::read_dir(root.join(".agents/skills")) else {
            continue;
        };
        let mut dirs: Vec<_> = dirs.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for dir in dirs {
            let Some(name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
                continue;
            };
            let key = format!("skills/{name}/SKILL.md");
            if !valid_name(&name) || tree.contains_key(&key) {
                continue;
            }
            let skill = dir.join("SKILL.md");
            let Ok(text) = std::fs::read_to_string(&skill) else {
                continue;
            };
            let fm = frontmatter(&text).0;
            if fm.get("name").is_some_and(|n| n != &name) {
                continue;
            }
            if !add(tree, key, &skill) {
                continue;
            }
            let Ok(scripts) = std::fs::read_dir(dir.join("scripts")) else {
                continue;
            };
            let mut scripts: Vec<_> = scripts.flatten().map(|e| e.path()).collect();
            scripts.sort();
            for script in scripts {
                if let Some(file) = script.file_name().and_then(|f| f.to_str()) {
                    if is_script(file) {
                        add(tree, format!("skills/{name}/scripts/{file}"), &script);
                    }
                }
            }
        }
    }
}

/// The body of one skill and the scripts it ships, for the load_skill tool.
pub fn load_skill(tree: &Tree, name: &str) -> Result<Value> {
    let text = tree
        .get(&format!("skills/{name}/SKILL.md"))
        .with_context(|| {
            format!(
                "Unknown skill `{name}`; available: {}",
                skills(tree)
                    .iter()
                    .map(|s| s.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?;
    let prefix = format!("skills/{name}/scripts/");
    Ok(json!({
        "skill": name,
        "instructions": frontmatter(text).1,
        "scripts": tree.keys().filter(|p| p.starts_with(&prefix)).collect::<Vec<_>>(),
    }))
}

pub fn tool_schemas(tree: &Tree, dynamic: bool, scripts_runnable: bool) -> Vec<Value> {
    let schema = |name: &str, description: &str, properties: Value, required: Value| json!({"type":"function","function":{"name":name,"description":description,"parameters":{"type":"object","properties":properties,"required":required,"additionalProperties":false}}});
    let mut list = vec![];
    if dynamic && !skills(tree).is_empty() {
        list.push(schema(
            "load_skill",
            "Load the full instructions of one harness skill listed under Available skills.",
            json!({"name":{"type":"string"}}),
            json!(["name"]),
        ));
    }
    if dynamic && !subagents(tree).is_empty() {
        list.push(schema(
            "delegate",
            "Hand a self-contained task to one harness subagent. It runs in its own context with your tools (writes only if it is allowed to) and returns its final answer. It cannot see this conversation, so include everything it needs.",
            json!({"agent":{"type":"string"},"task":{"type":"string","maxLength":16000}}),
            json!(["agent","task"]),
        ));
    }
    if scripts_runnable && !scripts(tree).is_empty() {
        list.push(schema(
            "run_script",
            "Run one harness helper script from the project root. Returns stdout, stderr and exit code.",
            json!({"path":{"type":"string"},"args":{"type":"array","maxItems":32,"items":{"type":"string","maxLength":4000}},"timeout":{"type":"integer","minimum":1,"maximum":120}}),
            json!(["path"]),
        ));
    }
    list
}

/// Write the script set of a tree to `<data>/harness/run/<sha>/` once and
/// return the absolute path of `script`.
pub fn materialize_script(
    data: &std::path::Path,
    tree: &Tree,
    script: &str,
) -> Result<std::path::PathBuf> {
    if !matches!(classify(script), Some(Kind::Script | Kind::SkillScript(_))) {
        bail!("Unknown harness script `{script}`");
    }
    let text = tree
        .get(script)
        .with_context(|| format!("Unknown harness script `{script}`"))?;
    let directory = data.join("harness/run").join(fingerprint(tree));
    let path = directory.join(script);
    if !path.exists() {
        std::fs::create_dir_all(path.parent().unwrap())?;
        crate::storage::atomic_write_bytes(&path, text.as_bytes())?;
    }
    Ok(path)
}
pub fn script_command(path: &std::path::Path, args: &[String]) -> String {
    let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
    let interpreter = if path.extension().is_some_and(|e| e == "py") {
        "python3"
    } else {
        "/bin/sh"
    };
    let mut command = format!("{interpreter} {}", quote(&path.to_string_lossy()));
    for arg in args {
        command.push(' ');
        command.push_str(&quote(arg));
    }
    command
}

// ---- storage ---------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Revision {
    pub id: String,
    pub project_id: String,
    /// Legacy revisions inline the tree. New revision records point to `trees/`.
    #[serde(default, skip_serializing)]
    pub tree: Tree,
    #[serde(default)]
    pub tree_sha256: String,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default)]
    pub note: String,
    #[serde(default)]
    pub job: Option<String>,
    pub created_ms: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Active {
    project_id: String,
    revision: String,
}

fn valid_hash(id: &str) -> bool {
    id.len() == 64
        && id
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn valid_revision_id(id: &str) -> bool {
    valid_hash(id)
        || (!id.is_empty()
            && id.len() <= 120
            && id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_'))
}
fn revisions_dir(data: &std::path::Path) -> std::path::PathBuf {
    data.join("harness/revisions")
}
fn trees_dir(data: &std::path::Path) -> std::path::PathBuf {
    data.join("harness/trees")
}
pub use crate::storage::now_ms;

pub fn save_revision(
    data: &std::path::Path,
    project_id: &str,
    tree: &Tree,
    origin: Option<String>,
    note: &str,
) -> Result<Revision> {
    save_revision_record(data, project_id, tree, origin, note, None)
}

pub fn save_job_revision(
    data: &std::path::Path,
    project_id: &str,
    tree: &Tree,
    job: String,
    origin: Option<String>,
    note: &str,
) -> Result<Revision> {
    save_revision_record(data, project_id, tree, origin, note, Some(job))
}

/// Deduplicate tree content, but preserve every save as a distinct revision.
fn save_revision_record(
    data: &std::path::Path,
    project_id: &str,
    tree: &Tree,
    origin: Option<String>,
    note: &str,
    job: Option<String>,
) -> Result<Revision> {
    let errors = validate(tree);
    if !errors.is_empty() {
        bail!("{}", errors.join("\n"));
    }
    if note.len() > 4000 {
        bail!("Revision note exceeds 4000 bytes");
    }
    if origin.as_deref().is_some_and(|id| !valid_revision_id(id)) {
        bail!("Invalid origin revision");
    }
    let tree_sha256 = fingerprint(tree);
    let tree_path = trees_dir(data).join(format!("{tree_sha256}.json"));
    std::fs::create_dir_all(tree_path.parent().unwrap())?;
    if !tree_path.exists() {
        match crate::evaluation::commit_new(&tree_path, tree) {
            Ok(()) => {}
            Err(_) if tree_path.exists() => {}
            Err(error) => return Err(error),
        }
    }
    let revision = Revision {
        id: crate::evaluation::new_id(),
        project_id: project_id.into(),
        tree: tree.clone(),
        tree_sha256,
        origin,
        note: note.into(),
        job,
        created_ms: now_ms(),
    };
    std::fs::create_dir_all(revisions_dir(data))?;
    let path = revisions_dir(data).join(format!("{}.json", revision.id));
    crate::evaluation::commit_new(&path, &revision)?;
    Ok(revision)
}

pub fn load_revision(data: &std::path::Path, id: &str) -> Result<Revision> {
    if !valid_revision_id(id) {
        bail!("Invalid harness revision");
    }
    let bytes = std::fs::read(revisions_dir(data).join(format!("{id}.json")))
        .context("Harness revision not found")?;
    let mut revision: Revision =
        serde_json::from_slice(&bytes).context("Invalid harness revision")?;
    if revision.id != id {
        bail!("Harness revision does not match its name");
    }
    if revision.tree_sha256.is_empty() {
        // Lazy legacy compatibility: no file is rewritten or migrated.
        revision.tree_sha256 = fingerprint(&revision.tree);
    } else {
        if !valid_hash(&revision.tree_sha256) {
            bail!("Invalid harness tree hash");
        }
        let bytes = std::fs::read(trees_dir(data).join(format!("{}.json", revision.tree_sha256)))
            .context("Harness revision tree not found")?;
        let tree: Tree = serde_json::from_slice(&bytes).context("Invalid harness tree")?;
        if fingerprint(&tree) != revision.tree_sha256 {
            bail!("Harness tree does not match its content hash");
        }
        revision.tree = tree;
    }
    Ok(revision)
}
pub fn list_revisions(data: &std::path::Path, project_id: &str) -> Result<Vec<Revision>> {
    let mut list = vec![];
    let Ok(entries) = std::fs::read_dir(revisions_dir(data)) else {
        return Ok(list);
    };
    for entry in entries {
        let name = entry?.file_name().to_string_lossy().to_string();
        if let Some(id) = name.strip_suffix(".json") {
            if let Ok(revision) = load_revision(data, id) {
                if revision.project_id == project_id {
                    list.push(revision);
                }
            }
        }
    }
    list.sort_by_key(|revision| std::cmp::Reverse((revision.created_ms, revision.id.clone())));
    list.truncate(200);
    Ok(list)
}
fn validate_active(a: &Active) -> Result<()> {
    if valid_revision_id(&a.revision) {
        Ok(())
    } else {
        bail!("Invalid harness revision")
    }
}
fn load_active(data: &std::path::Path) -> Result<Vec<Active>> {
    crate::state_file::load_list(
        data.join("harness").as_path(),
        "active",
        "harness",
        validate_active,
    )
}
pub fn active_revision(data: &std::path::Path, project_id: &str) -> Result<Option<Revision>> {
    match load_active(data)?
        .into_iter()
        .find(|a| a.project_id == project_id)
    {
        Some(active) => load_revision(data, &active.revision).map(Some),
        None => Ok(None),
    }
}
/// The tree a turn of this project runs with; empty when none is active.
pub fn active_tree(data: &std::path::Path, project_id: &str) -> Result<Tree> {
    Ok(active_revision(data, project_id)?
        .map(|r| r.tree)
        .unwrap_or_default())
}
pub fn activate(data: &std::path::Path, project_id: &str, revision: Option<&str>) -> Result<()> {
    if let Some(id) = revision {
        if load_revision(data, id)?.project_id != project_id {
            bail!("Revision belongs to another project");
        }
    }
    std::fs::create_dir_all(data.join("harness"))?;
    crate::state_file::update_list(
        data.join("harness").as_path(),
        "active",
        "harness",
        validate_active,
        |list| {
            list.retain(|a| a.project_id != project_id);
            if let Some(id) = revision {
                list.push(Active {
                    project_id: project_id.into(),
                    revision: id.into(),
                });
            }
            Ok(())
        },
    )
}

// ---- HTTP ------------------------------------------------------------------

fn bad(e: impl ToString) -> crate::ApiError {
    error(StatusCode::BAD_REQUEST, e)
}
fn known_project(app: &App, id: &str) -> std::result::Result<(), crate::ApiError> {
    if app
        .projects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .any(|p| p.id == id)
    {
        Ok(())
    } else {
        Err(error(StatusCode::NOT_FOUND, "Project not found"))
    }
}
fn summary(revision: &Revision) -> Value {
    json!({
        "id": revision.id,
        "tree_sha256": revision.tree_sha256,
        "origin": revision.origin,
        "note": revision.note,
        "job": revision.job,
        "created_ms": revision.created_ms,
        "files": revision.tree.len(),
        "skills": skills(&revision.tree).len(),
        "subagents": subagents(&revision.tree).len(),
        "always_on_chars": always_on_chars(&revision.tree),
    })
}
pub fn describe(tree: &Tree) -> Value {
    json!({
        "tree": tree,
        "errors": validate(tree),
        "always_on_chars": always_on_chars(tree),
        "always_on_cap": ALWAYS_ON_CAP,
        "skills": skills(tree),
        "subagents": subagents(tree).iter().map(|a| json!({"name":a.name,"description":a.description,"writes":a.writes})).collect::<Vec<_>>(),
        "scripts": scripts(tree),
        "preview": compose_system(tree, true, true),
    })
}

#[derive(Deserialize)]
pub(crate) struct ProjectQuery {
    project_id: String,
}
pub(crate) async fn get_api(
    State(app): State<App>,
    Query(q): Query<ProjectQuery>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        known_project(&app, &q.project_id)?;
        let active = active_revision(&app.data, &q.project_id).map_err(bad)?;
        let revisions = list_revisions(&app.data, &q.project_id).map_err(bad)?;
        let tree = active.as_ref().map(|r| r.tree.clone()).unwrap_or_default();
        Ok(Json(json!({
            "project_id": q.project_id,
            "active": active.as_ref().map(|r| r.id.clone()),
            "current": describe(&tree),
            "revisions": revisions.iter().map(summary).collect::<Vec<_>>(),
        })))
    })
    .await
}
pub(crate) async fn revision_api(
    State(app): State<App>,
    Path(id): Path<String>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        let revision = load_revision(&app.data, &id).map_err(crate::not_found)?;
        let parent = revision
            .origin
            .as_deref()
            .and_then(|o| load_revision(&app.data, o).ok())
            .map(|r| r.tree)
            .unwrap_or_default();
        Ok(Json(json!({
            "revision": summary(&revision),
            "project_id": revision.project_id,
            "current": describe(&revision.tree),
            "diff_from_origin": diff(&parent, &revision.tree),
        })))
    })
    .await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ValidateRequest {
    project_id: String,
    tree: Tree,
}

/// Validate and preview a draft without creating a revision or activating it.
pub(crate) async fn validate_api(
    State(app): State<App>,
    Json(request): Json<ValidateRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        known_project(&app, &request.project_id)?;
        let active = active_revision(&app.data, &request.project_id)
            .map_err(bad)?
            .map(|revision| revision.tree)
            .unwrap_or_default();
        let tree = autotrigger(&request.tree);
        Ok(Json(json!({
            "current": describe(&tree),
            "diff_from_active": diff(&active, &tree),
        })))
    })
    .await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SaveRequest {
    project_id: String,
    tree: Tree,
    #[serde(default)]
    note: String,
    #[serde(default)]
    activate: bool,
}
pub(crate) async fn save_api(
    State(app): State<App>,
    Json(request): Json<SaveRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        known_project(&app, &request.project_id)?;
        let origin = active_revision(&app.data, &request.project_id)
            .map_err(bad)?
            .map(|r| r.id);
        let tree = autotrigger(&request.tree);
        let revision = save_revision(&app.data, &request.project_id, &tree, origin, &request.note)
            .map_err(bad)?;
        if request.activate {
            activate(&app.data, &request.project_id, Some(&revision.id)).map_err(bad)?;
        }
        Ok(Json(
            json!({"revision": summary(&revision), "current": describe(&revision.tree)}),
        ))
    })
    .await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ActivateRequest {
    project_id: String,
    revision: Option<String>,
}
pub(crate) async fn activate_api(
    State(app): State<App>,
    Json(request): Json<ActivateRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        known_project(&app, &request.project_id)?;
        activate(&app.data, &request.project_id, request.revision.as_deref()).map_err(bad)?;
        Ok(Json(json!({"active": request.revision})))
    })
    .await
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ImportSkill {
    project_id: String,
    text: String,
    #[serde(default)]
    activate: bool,
}
/// Turn a `SKILL.md` (the format of `plugins/*.SKILL.md`) into a harness
/// skill on top of the active tree.
pub(crate) async fn import_skill_api(
    State(app): State<App>,
    Json(request): Json<ImportSkill>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        known_project(&app, &request.project_id)?;
        let fields = frontmatter(&request.text).0;
        let name = fields
            .get("name")
            .filter(|n| valid_name(n))
            .ok_or_else(|| {
                bad("SKILL.md needs frontmatter name of lowercase letters, digits, - or _")
            })?
            .clone();
        let active = active_revision(&app.data, &request.project_id).map_err(bad)?;
        let mut tree = active.as_ref().map(|r| r.tree.clone()).unwrap_or_default();
        tree.insert(format!("skills/{name}/SKILL.md"), request.text.clone());
        let tree = autotrigger(&tree);
        let revision = save_revision(
            &app.data,
            &request.project_id,
            &tree,
            active.map(|r| r.id),
            &format!("import skill {name}"),
        )
        .map_err(bad)?;
        if request.activate {
            activate(&app.data, &request.project_id, Some(&revision.id)).map_err(bad)?;
        }
        Ok(Json(
            json!({"revision": summary(&revision), "current": describe(&revision.tree)}),
        ))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(files: &[(&str, &str)]) -> Tree {
        files
            .iter()
            .map(|(p, t)| (p.to_string(), t.to_string()))
            .collect()
    }
    const SKILL: &str = "---\nname: cite\ndescription: the answer quotes a source file\n---\nQuote the exact line and path.\n";

    #[test]
    fn workspace_skills_merge_from_dot_agents() {
        let root = std::env::temp_dir().join(format!("allpaka-agents-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let base = root.join(".agents/skills");
        for (dir, text) in [
            ("cite", "---\nname: cite\n---\nworkspace copy"),
            (
                "note",
                "---\nname: note\ndescription: write notes\n---\nbody",
            ),
            ("Bad", "---\nname: Bad\n---\n"),
            ("mismatch", "---\nname: other\n---\n"),
        ] {
            std::fs::create_dir_all(base.join(dir)).unwrap();
            std::fs::write(base.join(dir).join("SKILL.md"), text).unwrap();
        }
        std::fs::create_dir_all(base.join("note/scripts")).unwrap();
        std::fs::write(base.join("note/scripts/run.sh"), "echo hi").unwrap();
        std::fs::write(base.join("note/scripts/readme.txt"), "x").unwrap();

        let mut t = tree(&[("skills/cite/SKILL.md", SKILL)]);
        merge_workspace_skills(&mut t, [root.as_path()]);
        std::fs::remove_dir_all(&root).unwrap();

        assert_eq!(t["skills/cite/SKILL.md"], SKILL, "harness skill wins");
        let names: Vec<_> = skills(&t).into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["cite", "note"]);
        assert_eq!(
            load_skill(&t, "note").unwrap()["scripts"],
            json!(["skills/note/scripts/run.sh"])
        );
        assert!(compose_system(&t, true, false).contains("- note: write notes"));
    }

    #[test]
    fn empty_and_placeholder_trees_compose_nothing() {
        assert_eq!(compose_system(&Tree::new(), true, true), "");
        let t = tree(&[(SYSTEM, "<!-- placeholder -->\n"), (MEMORY, "  ")]);
        assert_eq!(compose_system(&t, true, true), "");
        assert!(validate(&t).is_empty());
    }

    #[test]
    fn compose_orders_sections_and_lists_dynamic_components() {
        let t = autotrigger(&tree(&[
            (SYSTEM, "Be exact."),
            (MEMORY, "In this workspace tests run with cargo."),
            ("skills/cite/SKILL.md", SKILL),
            (
                "subagents/review/AGENT.md",
                "---\ndescription: second opinion\n---\nReview critically.",
            ),
            ("scripts/count.py", "\"\"\"Count lines.\"\"\"\nprint(1)\n"),
        ]));
        let text = compose_system(&t, true, true);
        let order = [
            "Be exact.",
            "# Operating guardrails",
            "load the `cite` skill",
            "# Long-term memory",
            "# Available skills",
            "- cite:",
            "# Available subagents",
            "- review: second opinion",
            "- scripts/count.py: Count lines.",
        ];
        let mut at = 0;
        for needle in order {
            let found = text[at..]
                .find(needle)
                .unwrap_or_else(|| panic!("{needle} missing or out of order in\n{text}"));
            at += found;
        }
        let swarm = compose_system(&t, false, false);
        assert!(!swarm.contains("Available skills") && !swarm.contains("Helper scripts"));
        assert!(validate(&t).is_empty(), "{:?}", validate(&t));
    }

    #[test]
    fn validation_reports_each_broken_rule() {
        let t = tree(&[
            ("skills/cite/SKILL.md", "---\nname: other\n---\nbody"),
            ("subagents/x/AGENT.md", "---\nwrites: maybe\n---\n"),
            ("notes.txt", "x"),
            (GUARDRAILS, "run scripts/missing.py first"),
            (
                HOOKS,
                "{\"post_tool\":[{\"inject\":\"a\",\"command\":\"b\"}]}",
            ),
            (SYSTEM, &"x".repeat(ALWAYS_ON_CAP + 1)),
        ]);
        let errors = validate(&t).join("\n");
        for expected in [
            "name must be `cite`",
            "needs a description",
            "never be loaded",
            "notes.txt: not a harness path",
            "scripts/missing.py",
            "exactly one of",
            "cap is 24000",
            "subagent prompt is empty",
        ] {
            assert!(errors.contains(expected), "missing {expected} in\n{errors}");
        }
    }

    #[test]
    fn autotrigger_only_adds_missing_triggers() {
        let t = autotrigger(&tree(&[("skills/cite/SKILL.md", SKILL)]));
        assert_eq!(
            t[GUARDRAILS],
            "- When the answer quotes a source file, load the `cite` skill.\n"
        );
        assert_eq!(autotrigger(&t), t);
    }

    #[test]
    fn frontmatter_and_skill_loading() {
        let (fields, body) = frontmatter(SKILL);
        assert_eq!(fields["name"], "cite");
        assert_eq!(body, "Quote the exact line and path.\n");
        let t = tree(&[
            ("skills/cite/SKILL.md", SKILL),
            ("skills/cite/scripts/find.sh", "# find\n"),
        ]);
        let loaded = load_skill(&t, "cite").unwrap();
        assert_eq!(loaded["scripts"], json!(["skills/cite/scripts/find.sh"]));
        assert!(load_skill(&t, "nope")
            .unwrap_err()
            .to_string()
            .contains("available: cite"));
    }

    #[test]
    fn hooks_match_names_prefixes_and_arguments() {
        let t = tree(&[(
            HOOKS,
            r#"{"pre_tool":[{"matcher":"write_file","args_contains":"Cargo.lock","block":"Never edit the lockfile."}],"post_tool":[{"matcher":"write_file","inject":"Reopen the file."},{"matcher":"mcp_*","inject":"Cite the tool."},{"matcher":"read_file","max_output":200}],"stop":[{"inject":"Check the deliverable."}]}"#,
        )]);
        let h = hooks(&t).unwrap();
        assert!(h.pre_tool[0].matches("write_file", r#"{"path":"ws/Cargo.lock"}"#));
        assert!(!h.pre_tool[0].matches("write_file", r#"{"path":"ws/src/a.rs"}"#));
        assert!(
            h.post_tool[0].matches("write_file", "{}")
                && !h.post_tool[0].matches("edit_file", "{}")
        );
        assert!(h.post_tool[1].matches("mcp_rag_search", "{}"));
        assert!(h.stop[0].matches("anything", ""));
        assert!(validate(&t).is_empty());
        for bad in [
            "{\"pre\":[]}",
            r#"{"pre_tool":[{"inject":"x"}]}"#,
            r#"{"post_tool":[{"block":"x"}]}"#,
            r#"{"pre_tool":[{"transform":"cat"}]}"#,
            r#"{"post_tool":[{"inject":"x","max_output":500}]}"#,
            r#"{"post_tool":[{"max_output":10}]}"#,
            r#"{"stop":[{"max_output":500}]}"#,
        ] {
            assert!(hooks(&tree(&[(HOOKS, bad)])).is_err(), "{bad}");
        }
        let long = "x".repeat(1000);
        let trimmed = trim_output(&long, 200);
        assert!(
            trimmed.starts_with(&"x".repeat(150))
                && trimmed.contains("trimmed 800 characters")
                && trimmed.ends_with(&"x".repeat(50))
        );
        assert_eq!(trim_output("short", 200), "short");
    }

    #[test]
    fn diff_and_similarity() {
        let a = tree(&[(SYSTEM, "one\ntwo\n"), (MEMORY, "m")]);
        let b = tree(&[(SYSTEM, "one\nthree\n"), ("skills/cite/SKILL.md", SKILL)]);
        let d = diff(&a, &b);
        assert_eq!(d.added, vec!["skills/cite/SKILL.md"]);
        assert_eq!(d.removed, vec![MEMORY]);
        assert_eq!(d.modified, vec![SYSTEM]);
        assert!(d.text.contains(" one\n-two\n+three\n"), "{}", d.text);
        assert_eq!(similarity(&[&a, &a]), Some(1.0));
        assert!(similarity(&[&a, &b]).unwrap() < 0.5);
        assert_eq!(similarity(&[&a]), None);
    }

    #[test]
    fn revisions_deduplicate_trees_but_keep_attempts_and_legacy_files() {
        let dir =
            std::env::temp_dir().join(format!("allpaka-harness-{}", crate::evaluation::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = tree(&[(SYSTEM, "Be exact.")]);
        let first = save_job_revision(&dir, "p", &t, "job-1".into(), None, "first").unwrap();
        let again = save_revision(&dir, "p", &t, Some(first.id.clone()), "again").unwrap();
        assert_ne!(first.id, again.id);
        assert_eq!(first.tree_sha256, again.tree_sha256);
        assert_eq!(first.job.as_deref(), Some("job-1"));
        assert_eq!(again.note, "again");
        assert_eq!(load_revision(&dir, &again.id).unwrap().tree, t);
        let tree_path = dir
            .join("harness/trees")
            .join(format!("{}.json", first.tree_sha256));
        assert!(tree_path.exists());
        assert_eq!(
            std::fs::read_dir(dir.join("harness/trees"))
                .unwrap()
                .count(),
            1
        );
        let record: Value = serde_json::from_slice(
            &std::fs::read(
                dir.join("harness/revisions")
                    .join(format!("{}.json", first.id)),
            )
            .unwrap(),
        )
        .unwrap();
        assert!(record.get("tree").is_none());
        assert_eq!(record["tree_sha256"], first.tree_sha256);

        assert!(save_revision(&dir, "p", &tree(&[("bad", "x")]), None, "").is_err());
        assert!(active_tree(&dir, "p").unwrap().is_empty());
        activate(&dir, "p", Some(&first.id)).unwrap();
        assert_eq!(active_revision(&dir, "p").unwrap().unwrap().id, first.id);
        activate(&dir, "p", Some(&again.id)).unwrap();
        assert_eq!(active_revision(&dir, "p").unwrap().unwrap().id, again.id);
        assert_eq!(active_tree(&dir, "p").unwrap(), t);
        assert!(active_tree(&dir, "q").unwrap().is_empty());
        assert!(activate(&dir, "q", Some(&first.id)).is_err());
        activate(&dir, "p", None).unwrap();
        assert!(active_tree(&dir, "p").unwrap().is_empty());
        assert_eq!(list_revisions(&dir, "p").unwrap().len(), 2);

        let legacy_id = "a".repeat(64);
        let legacy_tree = tree(&[(SYSTEM, "Legacy inline tree.")]);
        std::fs::write(
            dir.join("harness/revisions")
                .join(format!("{legacy_id}.json")),
            serde_json::to_vec(&json!({
                "id":legacy_id,"project_id":"p","tree":legacy_tree,
                "origin":null,"note":"legacy","created_ms":1
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(load_revision(&dir, &legacy_id).unwrap().tree, legacy_tree);
        activate(&dir, "p", Some(&legacy_id)).unwrap();
        assert_eq!(active_tree(&dir, "p").unwrap(), legacy_tree);
        assert!(!dir
            .join("harness/trees")
            .join(format!("{}.json", fingerprint(&legacy_tree)))
            .exists());
        assert!(load_revision(&dir, "../legacy").is_err());

        let script =
            materialize_script(&dir, &tree(&[("scripts/a.sh", "echo hi")]), "scripts/a.sh")
                .unwrap();
        assert_eq!(std::fs::read_to_string(&script).unwrap(), "echo hi");
        assert!(script_command(&script, &["it's".into()]).ends_with("'it'\\''s'"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
