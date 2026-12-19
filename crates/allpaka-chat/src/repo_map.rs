//! Pure-Rust multi-language structural Repo Map with cross-file symbol importance ranking.
//!
//! Indexes source files safely (skipping symlinks, build/cache directories, and `data_dir`),
//! extracts concise definitions across Rust, TypeScript/JavaScript, Python, Go, C/C++, Java/C#,
//! ranks files by cross-file symbol references + focus/query boosts, and packs a bounded `<repo-map>`
//! summary fitting inside `max_tokens`.

use crate::context::Project;
use crate::ext::{get_session, project_for_session, resolve_project_root};
use crate::{bad_request, ApiResult, App};
use anyhow::{bail, Result};
use axum::{
    extract::{Path as AxumPath, Query, State},
    Json,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

const MAX_FILES_VISITED: usize = 5_000;
const MAX_TOTAL_BYTES: u64 = 24 * 1024 * 1024;
const MAX_FILE_BYTES: u64 = 1024 * 1024;

#[derive(Clone, Debug)]
pub(crate) struct RepoMapOptions {
    pub path: Option<String>,
    pub query: Option<String>,
    pub focus_files: Vec<String>,
    pub max_tokens: usize,
    pub include_private: bool,
}

impl Default for RepoMapOptions {
    fn default() -> Self {
        Self {
            path: None,
            query: None,
            focus_files: Vec::new(),
            max_tokens: 2000,
            include_private: false,
        }
    }
}

pub(crate) fn schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "repo_map",
            "description": "Build a ranked structural map of classes, structs, traits, interfaces, and functions across the repository without reading whole files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "Optional sub-directory (`alias/sub` or relative path)" },
                    "query": { "type": "string", "description": "Optional symbol or path substring boost" },
                    "focus_files": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of priority files to boost in ranking"
                    },
                    "max_tokens": { "type": "integer", "minimum": 200, "maximum": 8000 },
                    "include_private": { "type": "boolean" }
                },
                "additionalProperties": false
            }
        }
    })
}

#[derive(Clone, Debug)]
struct SymbolDef {
    kind: &'static str,
    name: String,
    line: usize,
    signature: String,
    is_public: bool,
}

#[derive(Clone, Debug)]
struct IndexedFile {
    display_path: String,
    lang: &'static str,
    symbols: Vec<SymbolDef>,
    tokens: HashSet<String>,
}

fn lang_for_path(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())?
        .to_ascii_lowercase();
    match ext.as_str() {
        "rs" => Some("rust"),
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Some("ts"),
        "py" | "pyi" => Some("python"),
        "go" => Some("go"),
        "c" | "cc" | "cpp" | "cxx" | "h" | "hpp" => Some("cpp"),
        "java" | "cs" => Some("jvm_clr"),
        _ => None,
    }
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "target"
                | "node_modules"
                | "dist"
                | "build"
                | "__pycache__"
                | ".venv"
                | "venv"
                | ".next"
                | "vendor"
                | "coverage"
        )
}

fn first_ident(s: &str) -> Option<String> {
    let mut started = false;
    let mut out = String::new();
    for ch in s.chars() {
        if !started {
            if ch.is_ascii_alphabetic() || ch == '_' {
                started = true;
                out.push(ch);
            } else if ch.is_whitespace() {
                continue;
            } else {
                break;
            }
        } else if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            break;
        }
    }
    if out.len() >= 2 {
        Some(out)
    } else {
        None
    }
}

fn compact_sig(line: &str) -> String {
    let trimmed = line.trim();
    let without_body = trimmed.split('{').next().unwrap_or(trimmed).trim();
    let single_ws = without_body
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if single_ws.chars().count() > 110 {
        let prefix: String = single_ws.chars().take(107).collect();
        format!("{prefix}...")
    } else {
        single_ws
    }
}

fn extract_symbols(lang: &'static str, text: &str, include_private: bool) -> Vec<SymbolDef> {
    let mut defs = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim_start();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('#')
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            continue;
        }
        let line_no = idx + 1;
        let maybe = match lang {
            "rust" => extract_rust(trimmed),
            "ts" => extract_ts(trimmed),
            "python" => extract_python(raw, trimmed),
            "go" => extract_go(trimmed),
            "cpp" => extract_cpp(raw, trimmed),
            "jvm_clr" => extract_jvm_clr(trimmed),
            _ => None,
        };
        if let Some((kind, name, is_public)) = maybe {
            if !include_private
                && !is_public
                && !matches!(kind, "struct" | "enum" | "trait" | "class" | "interface")
            {
                continue;
            }
            defs.push(SymbolDef {
                kind,
                name,
                line: line_no,
                signature: compact_sig(trimmed),
                is_public,
            });
        }
    }
    defs
}

fn extract_rust(line: &str) -> Option<(&'static str, String, bool)> {
    let is_pub = line.starts_with("pub ") || line.starts_with("pub(");
    let mut rest = line;
    if rest.starts_with("pub(") {
        if let Some(end) = rest.find(')') {
            rest = rest[end + 1..].trim_start();
        }
    } else if let Some(after) = rest.strip_prefix("pub ") {
        rest = after.trim_start();
    }
    for prefix in ["async ", "unsafe ", "const ", "extern \"C\" "] {
        if let Some(after) = rest.strip_prefix(prefix) {
            if prefix == "const " && !after.starts_with("fn ") && !after.starts_with("unsafe ") {
                break;
            }
            rest = after.trim_start();
        }
    }
    let (kind, after) = if let Some(a) = rest.strip_prefix("fn ") {
        ("fn", a)
    } else if let Some(a) = rest.strip_prefix("struct ") {
        ("struct", a)
    } else if let Some(a) = rest.strip_prefix("enum ") {
        ("enum", a)
    } else if let Some(a) = rest.strip_prefix("trait ") {
        ("trait", a)
    } else if let Some(a) = rest.strip_prefix("mod ") {
        ("mod", a)
    } else if let Some(a) = rest.strip_prefix("type ") {
        ("type", a)
    } else if let Some(a) = rest.strip_prefix("impl ") {
        let clean = a.trim_start_matches('<');
        ("impl", clean)
    } else {
        let a = rest.strip_prefix("macro_rules! ")?;
        ("macro", a)
    };
    let name = first_ident(after)?;
    Some((kind, name, is_pub))
}

fn extract_ts(line: &str) -> Option<(&'static str, String, bool)> {
    let is_pub = line.starts_with("export ");
    let mut rest = line.strip_prefix("export ").unwrap_or(line).trim_start();
    rest = rest.strip_prefix("default ").unwrap_or(rest).trim_start();
    rest = rest.strip_prefix("declare ").unwrap_or(rest).trim_start();
    rest = rest.strip_prefix("async ").unwrap_or(rest).trim_start();
    let (kind, after) = if let Some(a) = rest.strip_prefix("function ") {
        ("function", a)
    } else if let Some(a) = rest.strip_prefix("class ") {
        ("class", a)
    } else if let Some(a) = rest.strip_prefix("interface ") {
        ("interface", a)
    } else if let Some(a) = rest.strip_prefix("type ") {
        ("type", a)
    } else if let Some(a) = rest.strip_prefix("enum ") {
        ("enum", a)
    } else if is_pub {
        let a = rest.strip_prefix("const ")?;
        if a.contains("=>") || a.contains("function(") {
            ("const_fn", a)
        } else {
            return None;
        }
    } else {
        return None;
    };
    let name = first_ident(after)?;
    Some((kind, name, is_pub))
}

fn extract_python(raw: &str, trimmed: &str) -> Option<(&'static str, String, bool)> {
    let top_level = !raw.starts_with(' ') && !raw.starts_with('\t');
    let rest = trimmed
        .strip_prefix("async ")
        .unwrap_or(trimmed)
        .trim_start();
    let (kind, after) = if let Some(a) = rest.strip_prefix("class ") {
        ("class", a)
    } else {
        let a = rest.strip_prefix("def ")?;
        ("def", a)
    };
    let name = first_ident(after)?;
    let is_pub = top_level && !name.starts_with('_');
    Some((kind, name, is_pub))
}

fn extract_go(line: &str) -> Option<(&'static str, String, bool)> {
    if let Some(after) = line.strip_prefix("func ") {
        let target = if after.starts_with('(') {
            after.split_once(')')?.1.trim_start()
        } else {
            after
        };
        let name = first_ident(target)?;
        let is_pub = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        return Some(("func", name, is_pub));
    }
    if let Some(after) = line.strip_prefix("type ") {
        let name = first_ident(after)?;
        let kind = if after.contains(" interface") {
            "interface"
        } else if after.contains(" struct") {
            "struct"
        } else {
            "type"
        };
        let is_pub = name.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        return Some((kind, name, is_pub));
    }
    None
}

fn extract_cpp(raw: &str, trimmed: &str) -> Option<(&'static str, String, bool)> {
    let top_level = !raw.starts_with(' ') && !raw.starts_with('\t');
    let (kind, after) = if let Some(a) = trimmed.strip_prefix("class ") {
        ("class", a)
    } else if let Some(a) = trimmed.strip_prefix("struct ") {
        ("struct", a)
    } else if let Some(a) = trimmed.strip_prefix("enum ") {
        ("enum", a.strip_prefix("class ").unwrap_or(a))
    } else if let Some(a) = trimmed.strip_prefix("namespace ") {
        ("namespace", a)
    } else if top_level
        && trimmed.contains('(')
        && !trimmed.contains(';')
        && !trimmed.starts_with("if")
        && !trimmed.starts_with("for")
        && !trimmed.starts_with("while")
    {
        let before_paren = trimmed.split('(').next()?.trim();
        let name = before_paren
            .split_whitespace()
            .last()?
            .trim_start_matches('*')
            .trim_start_matches('&');
        let clean = name.rsplit("::").next().unwrap_or(name);
        if clean.len() >= 2 && clean.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Some(("fn", clean.to_owned(), true));
        }
        return None;
    } else {
        return None;
    };
    let name = first_ident(after)?;
    Some((kind, name, top_level))
}

fn extract_jvm_clr(trimmed: &str) -> Option<(&'static str, String, bool)> {
    let is_pub = trimmed.starts_with("public ");
    let mut rest = trimmed;
    for mod_kw in [
        "public ",
        "private ",
        "protected ",
        "internal ",
        "static ",
        "final ",
        "abstract ",
        "sealed ",
        "async ",
    ] {
        if let Some(after) = rest.strip_prefix(mod_kw) {
            rest = after.trim_start();
        }
    }
    for (kw, kind) in [
        ("class ", "class"),
        ("interface ", "interface"),
        ("record ", "record"),
        ("enum ", "enum"),
        ("struct ", "struct"),
    ] {
        if let Some(after) = rest.strip_prefix(kw) {
            let name = first_ident(after)?;
            return Some((kind, name, is_pub));
        }
    }
    None
}

fn collect_tokens(text: &str) -> HashSet<String> {
    let mut tokens = HashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur.len() >= 3 && cur.len() <= 64 {
                tokens.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 3 && cur.len() <= 64 {
        tokens.insert(cur);
    }
    tokens
}

pub(crate) fn build(
    project: &Project,
    working_dir: Option<&str>,
    excluded: Option<&Path>,
    opts: RepoMapOptions,
) -> Result<Value> {
    let max_tokens = opts.max_tokens.clamp(200, 8000);
    let max_bytes = max_tokens * 4;
    let query_lower = opts
        .query
        .as_deref()
        .map(str::trim)
        .filter(|q| !q.is_empty())
        .map(str::to_ascii_lowercase);
    let focus_set: Vec<String> = opts
        .focus_files
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let mut roots_to_scan: Vec<(String, PathBuf, PathBuf)> = Vec::new();
    if let Some(path_arg) = opts
        .path
        .as_deref()
        .map(str::trim)
        .filter(|p| !p.is_empty() && *p != ".")
    {
        let (root, rel) = resolve_project_root(project, path_arg, false)?;
        let canon_root = root
            .path
            .canonicalize()
            .unwrap_or_else(|_| root.path.clone());
        let start = if rel == "." {
            canon_root.clone()
        } else {
            crate::tools::resolve(&canon_root, &rel, false)?
        };
        roots_to_scan.push((root.alias.clone(), canon_root, start));
    } else if let Some(wd) = working_dir
        .map(str::trim)
        .filter(|w| !w.is_empty() && *w != ".")
    {
        if let Ok((root, rel)) = resolve_project_root(project, wd, false) {
            let canon_root = root
                .path
                .canonicalize()
                .unwrap_or_else(|_| root.path.clone());
            let start = if rel == "." {
                canon_root.clone()
            } else {
                crate::tools::resolve(&canon_root, &rel, false)
                    .unwrap_or_else(|_| canon_root.clone())
            };
            roots_to_scan.push((root.alias.clone(), canon_root, start));
        }
    }
    if roots_to_scan.is_empty() {
        for root in &project.roots {
            let canon = root
                .path
                .canonicalize()
                .unwrap_or_else(|_| root.path.clone());
            if canon.exists() {
                roots_to_scan.push((root.alias.clone(), canon.clone(), canon));
            }
        }
    }
    if roots_to_scan.is_empty() {
        bail!("No accessible project roots");
    }

    let excluded_canon = excluded.and_then(|p| p.canonicalize().ok());
    let mut visited = 0usize;
    let mut total_bytes = 0u64;
    let mut truncated = false;
    let mut files: Vec<IndexedFile> = Vec::new();

    for (alias, canon_root, start_path) in roots_to_scan {
        let mut stack = vec![start_path];
        while let Some(path) = stack.pop() {
            visited += 1;
            if visited > MAX_FILES_VISITED {
                truncated = true;
                break;
            }
            if excluded.is_some_and(|ex| path.starts_with(ex))
                || excluded_canon
                    .as_ref()
                    .is_some_and(|ex| path.starts_with(ex))
            {
                continue;
            }
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                let Ok(rd) = std::fs::read_dir(&path) else {
                    continue;
                };
                let mut children = Vec::new();
                for entry in rd.flatten() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if should_skip_dir(&name) {
                        continue;
                    }
                    children.push(entry.path());
                }
                children.sort();
                stack.extend(children.into_iter().rev());
                continue;
            }
            if !meta.is_file() || meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let Some(lang) = lang_for_path(&path) else {
                continue;
            };
            if total_bytes + meta.len() > MAX_TOTAL_BYTES {
                truncated = true;
                break;
            }
            let Ok(text) = crate::tools::read_text(&path, MAX_FILE_BYTES as usize) else {
                continue;
            };
            total_bytes += meta.len();
            let symbols = extract_symbols(lang, &text, opts.include_private);
            let rel = path
                .strip_prefix(&canon_root)
                .map(|p| p.to_string_lossy().replace('\\', "/"))
                .unwrap_or_else(|_| path.to_string_lossy().into_owned());
            let display_path = if project.roots.len() > 1 {
                format!("{alias}/{rel}")
            } else {
                rel
            };
            let tokens = collect_tokens(&text);
            files.push(IndexedFile {
                display_path,
                lang,
                symbols,
                tokens,
            });
        }
    }

    // Count cross-file occurrences per symbol name
    let mut file_presence: HashMap<String, usize> = HashMap::new();
    for f in &files {
        for tok in &f.tokens {
            *file_presence.entry(tok.clone()).or_default() += 1;
        }
    }

    type RankedFile<'a> = (usize, &'a IndexedFile, Vec<(&'a SymbolDef, usize)>);
    let symbols_total: usize = files.iter().map(|f| f.symbols.len()).sum();
    let mut ranked: Vec<RankedFile<'_>> = files
        .iter()
        .filter(|f| !f.symbols.is_empty())
        .map(|f| {
            let path_lower = f.display_path.to_ascii_lowercase();
            let focus_boost = if focus_set
                .iter()
                .any(|p| path_lower.ends_with(p) || path_lower.contains(p))
            {
                50usize
            } else {
                0
            };
            let path_query_boost = query_lower
                .as_deref()
                .filter(|q| path_lower.contains(q))
                .map_or(0, |_| 25);

            let mut scored_syms: Vec<(&SymbolDef, usize)> = f
                .symbols
                .iter()
                .map(|sym| {
                    let global_hits = file_presence.get(&sym.name).copied().unwrap_or(1);
                    let cross_refs = global_hits.saturating_sub(1);
                    let pub_bonus = usize::from(sym.is_public) * 2;
                    let q_bonus = query_lower
                        .as_deref()
                        .filter(|q| sym.name.to_ascii_lowercase().contains(q))
                        .map_or(0, |_| 30);
                    let sym_score = 1 + cross_refs * 3 + pub_bonus + q_bonus;
                    (sym, sym_score)
                })
                .collect();
            scored_syms.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.line.cmp(&b.0.line)));
            let file_score = focus_boost
                + path_query_boost
                + scored_syms.iter().take(12).map(|(_, s)| *s).sum::<usize>();
            (file_score, f, scored_syms)
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.display_path.cmp(&b.1.display_path))
    });

    let mut map_out = String::new();
    let mut file_summaries = Vec::new();
    let mut files_shown = 0usize;
    let mut budget_truncated = truncated;

    for (score, f, syms) in ranked {
        let mut block = format!("{} (score={}, lang={}):\n", f.display_path, score, f.lang);
        let mut shown_names = Vec::new();
        for (sym, _) in syms.iter().take(18) {
            block.push_str(&format!(
                "  L{} [{}]: {}\n",
                sym.line, sym.kind, sym.signature
            ));
            shown_names.push(sym.name.clone());
        }
        if syms.len() > 18 {
            block.push_str(&format!("  … +{} more symbols\n", syms.len() - 18));
        }
        if map_out.len() + block.len() > max_bytes && files_shown > 0 {
            budget_truncated = true;
            break;
        }
        if map_out.len() + block.len() > max_bytes {
            let cut = crate::spill::floor_char_boundary(&block, max_bytes);
            map_out.push_str(&block[..cut]);
            budget_truncated = true;
            files_shown += 1;
            file_summaries.push(json!({
                "path": f.display_path,
                "lang": f.lang,
                "score": score,
                "symbol_count": f.symbols.len(),
                "top_symbols": shown_names,
            }));
            break;
        }
        map_out.push_str(&block);
        files_shown += 1;
        file_summaries.push(json!({
            "path": f.display_path,
            "lang": f.lang,
            "score": score,
            "symbol_count": f.symbols.len(),
            "top_symbols": shown_names,
        }));
    }

    let estimated_tokens = map_out.len().div_ceil(4);
    Ok(json!({
        "map": map_out,
        "files_indexed": files.len(),
        "files_shown": files_shown,
        "symbols_total": symbols_total,
        "estimated_tokens": estimated_tokens,
        "truncated": budget_truncated,
        "files": file_summaries,
    }))
}

#[derive(Deserialize)]
pub(crate) struct RepoMapQuery {
    path: Option<String>,
    query: Option<String>,
    max_tokens: Option<usize>,
    include_private: Option<bool>,
}

pub(crate) async fn project_api(
    State(app): State<App>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<RepoMapQuery>,
) -> ApiResult<Value> {
    let project = app
        .projects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|p| p.id == id)
        .cloned()
        .ok_or_else(|| crate::not_found("Project not found"))?;
    let opts = RepoMapOptions {
        path: q.path,
        query: q.query,
        focus_files: Vec::new(),
        max_tokens: q.max_tokens.unwrap_or(2000),
        include_private: q.include_private.unwrap_or(false),
    };
    let data = app.data.clone();
    crate::blocking(move || build(&project, None, Some(data.as_ref()), opts))
        .await
        .map(Json)
        .map_err(bad_request)
}

pub(crate) async fn session_api(
    State(app): State<App>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<RepoMapQuery>,
) -> ApiResult<Value> {
    let shared = get_session(&app, &id)?;
    let (_, _, project) = project_for_session(&app, &shared)?;
    let working_dir = shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .working_dir
        .clone();
    let focus_files: Vec<String> = shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .file_checkpoints
        .iter()
        .rev()
        .take(6)
        .map(|cp| cp.path.clone())
        .collect();
    let opts = RepoMapOptions {
        path: q.path,
        query: q.query,
        focus_files,
        max_tokens: q.max_tokens.unwrap_or(2000),
        include_private: q.include_private.unwrap_or(false),
    };
    let data = app.data.clone();
    crate::blocking(move || build(&project, working_dir.as_deref(), Some(data.as_ref()), opts))
        .await
        .map(Json)
        .map_err(bad_request)
}

pub(crate) fn auto_prompt_block(
    project: &Project,
    working_dir: Option<&str>,
    excluded: Option<&Path>,
    focus_files: Vec<String>,
) -> Option<String> {
    let opts = RepoMapOptions {
        path: None,
        query: None,
        focus_files,
        max_tokens: 1200,
        include_private: false,
    };
    let val = build(project, working_dir, excluded, opts).ok()?;
    let map = val["map"].as_str()?.trim();
    if map.is_empty() {
        return None;
    }
    Some(format!("<repo-map>\n{}\n</repo-map>", map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::Root;

    #[test]
    fn repo_map_indexes_multilang_and_ranks_referenced_files_first() {
        let root = std::env::temp_dir().join(format!("repomap-{}", crate::storage::now_ms()));
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("target")).unwrap();
        std::fs::write(
            root.join("src/core.rs"),
            "pub struct Engine {\n  pub state: i32,\n}\npub fn run_engine(e: &Engine) {}\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/a_caller.rs"),
            "use crate::core::{Engine, run_engine};\nfn helper() { let _ = run_engine(&Engine { state: 1 }); }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/b_caller.ts"),
            "export class DashboardView { render() { return run_engine(); } }\nexport interface ApiConfig { url: string }\n",
        )
        .unwrap();
        std::fs::write(
            root.join("src/scripts.py"),
            "class HelperRunner:\n    pass\ndef run_task(x):\n    return Engine\n",
        )
        .unwrap();
        std::fs::write(
            root.join("target/generated.rs"),
            "pub fn ignored_target() {}\n",
        )
        .unwrap();

        let project = Project {
            id: "p".into(),
            name: "p".into(),
            instructions: String::new(),
            roots: vec![Root {
                alias: "repo".into(),
                path: root.clone(),
                writable: true,
                repository: false,
                ssh: None,
            }],
        };

        let out = build(
            &project,
            None,
            None,
            RepoMapOptions {
                include_private: true,
                max_tokens: 2000,
                ..Default::default()
            },
        )
        .unwrap();
        let map = out["map"].as_str().unwrap();
        assert!(!map.contains("ignored_target"));
        assert!(map.contains("src/core.rs"));
        assert!(map.contains("DashboardView"));
        assert!(map.contains("HelperRunner"));
        let files = out["files"].as_array().unwrap();
        // `core.rs` defines Engine & run_engine referenced by all 3 other files, so it ranks #1.
        assert_eq!(files[0]["path"].as_str(), Some("src/core.rs"));

        let small = build(
            &project,
            None,
            None,
            RepoMapOptions {
                max_tokens: 200,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(small["map"].as_str().unwrap().len() <= 800);

        let _ = std::fs::remove_dir_all(&root);
    }
}
