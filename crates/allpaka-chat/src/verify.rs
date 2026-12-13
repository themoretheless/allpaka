//! Sandboxed verification engine (`verify_project`, `POST /api/sessions/:id/verify`,
//! and `auto_verify` pre-completion gate).
//!
//! Detects stack-specific fast/full verification commands without executing untrusted files
//! during detection, runs commands through [`crate::sandbox::build_command`] +
//! [`crate::runtime::exec::run_bounded`], spills long output cleanly, and parses concise
//! compiler/linter/test diagnostics for Rust, TypeScript, Python, and Go/C++.

use crate::context::Project;
use crate::ext::{get_session, project_for_session, resolve_project_root};
use crate::{bad_request, persist, storage, ApiResult, App, Settings};
use anyhow::{bail, Context, Result};
use axum::{
    extract::{Path as AxumPath, State},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

const MAX_DIAGNOSTICS: usize = 50;
const INLINE_OUTPUT_LIMIT: usize = 8 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct VerificationDiagnostic {
    pub severity: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub line: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub col: Option<usize>,
    pub message: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct VerificationCommandResult {
    pub command: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub duration_ms: u64,
    pub output_preview: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<VerificationDiagnostic>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct VerificationReport {
    pub ok: bool,
    pub stack: String,
    pub profile: String,
    pub ran_at_ms: u64,
    pub duration_ms: u64,
    pub commands: Vec<VerificationCommandResult>,
    pub diagnostics_count: usize,
}

pub(crate) fn schema() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": "verify_project",
            "description": "Run deterministic sandboxed project verification checks (compiler, typecheck, linter, tests) and return structured pass/fail status and parsed diagnostics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "string",
                        "enum": ["fast", "full"],
                        "description": "fast runs check/lint/typecheck; full also runs test suites."
                    },
                    "commands": {
                        "type": "array",
                        "items": { "type": "string", "minLength": 1, "maxLength": 512 },
                        "maxItems": 4,
                        "description": "Optional explicit verification commands overriding stack defaults."
                    }
                },
                "additionalProperties": false
            }
        }
    })
}

pub(crate) fn detect_stack(dir: &Path) -> (&'static str, Vec<String>, Vec<String>) {
    if dir.join("Cargo.toml").is_file() {
        return (
            "rust",
            vec!["cargo check".into()],
            vec!["cargo check".into(), "cargo test".into()],
        );
    }
    if dir.join("package.json").is_file() {
        let mut fast = Vec::new();
        let mut full = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(dir.join("package.json")) {
            if let Ok(pkg) = serde_json::from_str::<Value>(&raw) {
                if let Some(scripts) = pkg["scripts"].as_object() {
                    if scripts.contains_key("typecheck") {
                        fast.push("npm run typecheck".to_string());
                        full.push("npm run typecheck".to_string());
                    } else if dir.join("tsconfig.json").is_file() {
                        fast.push("npx tsc --noEmit".to_string());
                        full.push("npx tsc --noEmit".to_string());
                    }
                    if scripts.contains_key("lint") {
                        fast.push("npm run lint".to_string());
                        full.push("npm run lint".to_string());
                    }
                    if scripts.contains_key("test") {
                        full.push("npm test".to_string());
                        if fast.is_empty() {
                            fast.push("npm test".to_string());
                        }
                    }
                }
            }
        }
        if fast.is_empty() && dir.join("tsconfig.json").is_file() {
            fast.push("npx tsc --noEmit".to_string());
            full.push("npx tsc --noEmit".to_string());
        }
        return ("node", fast, full);
    }
    if dir.join("go.mod").is_file() {
        return (
            "go",
            vec!["go vet ./...".into()],
            vec!["go vet ./...".into(), "go test ./...".into()],
        );
    }
    if dir.join("pyproject.toml").is_file() || dir.join("pytest.ini").is_file() {
        return (
            "python",
            vec!["python3 -m compileall -q .".into()],
            vec!["python3 -m compileall -q .".into(), "pytest -q".into()],
        );
    }
    if dir.join("Makefile").is_file() {
        return ("make", vec!["make test".into()], vec!["make test".into()]);
    }
    ("unknown", Vec::new(), Vec::new())
}

fn parse_line_col_diag(line: &str) -> Option<VerificationDiagnostic> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Rust arrow: `--> src/lib.rs:12:5`
    if let Some(loc) = trimmed.strip_prefix("--> ") {
        let mut parts = loc.rsplitn(3, ':');
        let col = parts.next()?.parse::<usize>().ok()?;
        let line_no = parts.next()?.parse::<usize>().ok()?;
        let file = parts.next()?.to_string();
        return Some(VerificationDiagnostic {
            severity: "error".into(),
            file: Some(file),
            line: Some(line_no),
            col: Some(col),
            message: "location".into(),
        });
    }
    // TypeScript: `src/app.ts(10,3): error TS2345: ...`
    if let (Some(open), Some(close)) = (trimmed.find('('), trimmed.find("): ")) {
        if open > 0 && close > open && trimmed[close + 3..].contains("error") {
            let file = trimmed[..open].trim().to_string();
            let coords = &trimmed[open + 1..close];
            if let Some((l, c)) = coords.split_once(',') {
                if let (Ok(ln), Ok(cn)) = (l.trim().parse::<usize>(), c.trim().parse::<usize>()) {
                    return Some(VerificationDiagnostic {
                        severity: "error".into(),
                        file: Some(file),
                        line: Some(ln),
                        col: Some(cn),
                        message: trimmed[close + 3..].trim().to_string(),
                    });
                }
            }
        }
    }
    // Python traceback: `File "/path/file.py", line 42`
    if let Some(after_file) = trimmed.strip_prefix("File \"") {
        if let Some((file, rest)) = after_file.split_once("\", line ") {
            let ln = rest
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .and_then(|s| s.parse::<usize>().ok());
            if let Some(line_no) = ln {
                return Some(VerificationDiagnostic {
                    severity: "error".into(),
                    file: Some(file.to_string()),
                    line: Some(line_no),
                    col: None,
                    message: trimmed.to_string(),
                });
            }
        }
    }
    // Generic Go / GCC / ESLint: `file.go:14:2: undefined: foo`
    let mut colon_parts = trimmed.splitn(4, ':');
    if let (Some(file), Some(l), Some(c), Some(msg)) = (
        colon_parts.next(),
        colon_parts.next(),
        colon_parts.next(),
        colon_parts.next(),
    ) {
        if !file.is_empty() && !file.contains(' ') {
            if let (Ok(line_no), Ok(col_no)) =
                (l.trim().parse::<usize>(), c.trim().parse::<usize>())
            {
                let sev = if msg.to_ascii_lowercase().contains("warning") {
                    "warning"
                } else {
                    "error"
                };
                return Some(VerificationDiagnostic {
                    severity: sev.into(),
                    file: Some(file.to_string()),
                    line: Some(line_no),
                    col: Some(col_no),
                    message: msg.trim().to_string(),
                });
            }
        }
    }
    None
}

pub(crate) fn parse_diagnostics(output: &str) -> Vec<VerificationDiagnostic> {
    let mut diags: Vec<VerificationDiagnostic> = Vec::new();
    let mut pending_rust_msg: Option<String> = None;

    for raw_line in output.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("error[") || trimmed.starts_with("error:") {
            if trimmed.starts_with("--> ") {
                continue;
            }
            pending_rust_msg = Some(trimmed.to_string());
            continue;
        }
        if let Some(mut diag) = parse_line_col_diag(raw_line) {
            if diag.message == "location" {
                diag.message = pending_rust_msg
                    .take()
                    .unwrap_or_else(|| "compiler diagnostic".into());
            }
            diags.push(diag);
            if diags.len() >= MAX_DIAGNOSTICS {
                break;
            }
        }
    }
    if let Some(msg) = pending_rust_msg {
        if diags.len() < MAX_DIAGNOSTICS {
            diags.push(VerificationDiagnostic {
                severity: "error".into(),
                file: None,
                line: None,
                col: None,
                message: msg,
            });
        }
    }
    diags
}

fn validate_verify_commands(cmds: &[String]) -> Result<Vec<String>> {
    if cmds.is_empty() {
        bail!("No verification commands detected or provided");
    }
    if cmds.len() > 4 {
        bail!("At most 4 verification commands may run in one verification pass");
    }
    let mut clean = Vec::with_capacity(cmds.len());
    for cmd in cmds {
        let t = cmd.trim();
        if t.is_empty() || t.len() > 512 || t.chars().any(char::is_control) {
            bail!("Invalid verification command `{t}`");
        }
        clean.push(t.to_owned());
    }
    Ok(clean)
}

pub(crate) async fn run_verification(
    app: &App,
    session_id: Option<&str>,
    project: &Project,
    settings: &Settings,
    working_dir: Option<&str>,
    profile: &str,
    custom_commands: Option<&[String]>,
) -> Result<VerificationReport> {
    if !matches!(profile, "fast" | "full") {
        bail!("Verification profile must be `fast` or `full`");
    }
    let cwd = if let Some(wd) = working_dir
        .map(str::trim)
        .filter(|w| !w.is_empty() && *w != ".")
    {
        let (root, rel) = resolve_project_root(project, wd, false)?;
        let canon = root
            .path
            .canonicalize()
            .unwrap_or_else(|_| root.path.clone());
        if rel == "." {
            canon
        } else {
            crate::tools::resolve(&canon, &rel, false)?
        }
    } else {
        let root = project.roots.first().context("No project root available")?;
        root.path
            .canonicalize()
            .unwrap_or_else(|_| root.path.clone())
    };

    let (stack, fast_cmds, full_cmds) = detect_stack(&cwd);
    let selected = if let Some(cmds) = custom_commands.filter(|c| !c.is_empty()) {
        validate_verify_commands(cmds)?
    } else if !settings.verify_commands.is_empty() {
        validate_verify_commands(&settings.verify_commands)?
    } else {
        let auto = if profile == "full" {
            full_cmds
        } else {
            fast_cmds
        };
        if auto.is_empty() {
            bail!(
                "Could not auto-detect verification commands for stack `{stack}`; pass explicit commands"
            );
        }
        auto
    };

    let writable_roots: Vec<_> = project
        .roots
        .iter()
        .filter(|r| r.writable)
        .map(|r| r.path.clone())
        .collect();
    let &(shell, flag) = crate::shell::program();
    let per_cmd_timeout = std::time::Duration::from_secs(if profile == "full" { 120 } else { 60 });
    let total_start = std::time::Instant::now();
    let mut results = Vec::new();
    let mut all_ok = true;
    let mut diag_total = 0usize;

    for command_str in selected {
        let cmd_start = std::time::Instant::now();
        let cmd = crate::sandbox::build_command(
            shell,
            &[flag.to_string(), command_str.clone()],
            &cwd,
            settings.sandbox_mode,
            &writable_roots,
            &app.data,
            false,
        )?;
        let (ok, exit_code, timed_out, combined) =
            match crate::run_bounded(cmd, None, per_cmd_timeout).await {
                Ok(out) => {
                    let ok = out.status.success();
                    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
                    let stderr_s = String::from_utf8_lossy(&out.stderr);
                    if !stderr_s.is_empty() {
                        if !text.is_empty() && !text.ends_with('\n') {
                            text.push('\n');
                        }
                        text.push_str(&stderr_s);
                    }
                    (ok, out.status.code(), false, text)
                }
                Err(err) if err.to_string().contains("timed out") => (
                    false,
                    None,
                    true,
                    format!("Verification command timed out: {err}"),
                ),
                Err(err) => return Err(err),
            };
        if !ok {
            all_ok = false;
        }
        let diagnostics = if ok {
            Vec::new()
        } else {
            parse_diagnostics(&combined)
        };
        diag_total += diagnostics.len();
        let (preview, spill_id, _, _) = crate::spill::truncate_or_spill(
            Some(&app.data),
            session_id,
            "verify_project",
            &combined,
            INLINE_OUTPUT_LIMIT,
        );
        results.push(VerificationCommandResult {
            command: command_str,
            ok,
            exit_code,
            timed_out,
            duration_ms: cmd_start.elapsed().as_millis() as u64,
            output_preview: preview,
            spill_id,
            diagnostics,
        });
        if !ok && profile == "fast" {
            break;
        }
    }

    Ok(VerificationReport {
        ok: all_ok,
        stack: stack.to_string(),
        profile: profile.to_string(),
        ran_at_ms: storage::now_ms(),
        duration_ms: total_start.elapsed().as_millis() as u64,
        commands: results,
        diagnostics_count: diag_total,
    })
}

#[derive(Deserialize)]
pub(crate) struct VerifyApiRequest {
    #[serde(default)]
    profile: Option<String>,
    #[serde(default)]
    commands: Option<Vec<String>>,
}

pub(crate) async fn session_verify_api(
    State(app): State<App>,
    AxumPath(id): AxumPath<String>,
    body: Option<Json<VerifyApiRequest>>,
) -> ApiResult<VerificationReport> {
    let shared = get_session(&app, &id)?;
    let (sid, settings, project) = project_for_session(&app, &shared)?;
    let (status, working_dir) = {
        let s = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (s.status, s.working_dir.clone())
    };
    if status == crate::SessionStatus::Running {
        return Err(bad_request(
            "Cannot run manual verification while session is running",
        ));
    }
    let req = body.map(|Json(b)| b).unwrap_or(VerifyApiRequest {
        profile: None,
        commands: None,
    });
    let profile = req.profile.as_deref().unwrap_or("fast");
    let report = run_verification(
        &app,
        Some(&sid),
        &project,
        &settings,
        working_dir.as_deref(),
        profile,
        req.commands.as_deref(),
    )
    .await
    .map_err(bad_request)?;

    shared
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .last_verification = Some(report.clone());
    persist(&app, &shared);
    Ok(Json(report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_project_stacks_cleanly() {
        let dir = std::env::temp_dir().join(format!("verify-detect-{}", storage::now_ms()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(detect_stack(&dir).0, "unknown");

        std::fs::write(dir.join("Cargo.toml"), "[package]\nname=\"x\"\n").unwrap();
        let (stack, fast, full) = detect_stack(&dir);
        assert_eq!(stack, "rust");
        assert_eq!(fast, vec!["cargo check"]);
        assert_eq!(full, vec!["cargo check", "cargo test"]);
        std::fs::remove_file(dir.join("Cargo.toml")).unwrap();

        std::fs::write(
            dir.join("package.json"),
            r#"{"scripts":{"typecheck":"tsc --noEmit","lint":"eslint .","test":"node --test"}}"#,
        )
        .unwrap();
        let (stack, fast, full) = detect_stack(&dir);
        assert_eq!(stack, "node");
        assert_eq!(fast, vec!["npm run typecheck", "npm run lint"]);
        assert_eq!(full, vec!["npm run typecheck", "npm run lint", "npm test"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_rust_ts_python_and_go_diagnostics() {
        let sample = "\
error[E0308]: mismatched types
 --> src/main.rs:14:9
src/web.ts(22,5): error TS2322: Type 'string' is not assignable to type 'number'.
  File \"app/run.py\", line 41, in main
pkg/srv.go:9:12: undefined: missingSym
";
        let diags = parse_diagnostics(sample);
        assert_eq!(diags.len(), 4);
        assert_eq!(diags[0].file.as_deref(), Some("src/main.rs"));
        assert_eq!(diags[0].line, Some(14));
        assert!(diags[0].message.contains("E0308"));
        assert_eq!(diags[1].file.as_deref(), Some("src/web.ts"));
        assert_eq!(diags[1].line, Some(22));
        assert_eq!(diags[2].file.as_deref(), Some("app/run.py"));
        assert_eq!(diags[2].line, Some(41));
        assert_eq!(diags[3].file.as_deref(), Some("pkg/srv.go"));
        assert_eq!(diags[3].line, Some(9));
    }
}
