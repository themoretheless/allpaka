//! OS-level process sandboxing and permission presets for command execution.
//!
//! Uses `sandbox-exec` (Seatbelt SBPL profiles) on macOS and `bwrap` (bubblewrap)
//! on Linux. Fail-closed semantics: requesting a sandboxed mode (`ReadOnly` or
//! `WorkspaceWrite`) on a host without an available backend returns an error
//! rather than silently running unsandboxed.

use anyhow::{bail, Result};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    Unsandboxed,
    ReadOnly,
    #[default]
    WorkspaceWrite,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalPolicy {
    Never,
    #[default]
    Commands,
    WritesAndCommands,
    Always,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PermissionPreset {
    pub id: &'static str,
    pub label: &'static str,
    pub description: &'static str,
    pub allow_writes: bool,
    pub sandbox_mode: SandboxMode,
    pub approval_policy: ApprovalPolicy,
}

const PRESETS: &[PermissionPreset] = &[
    PermissionPreset {
        id: "readonly_audit",
        label: "Read-only audit",
        description: "Workspace read-only; commands run inside a read-only offline sandbox with command approval.",
        allow_writes: false,
        sandbox_mode: SandboxMode::ReadOnly,
        approval_policy: ApprovalPolicy::Commands,
    },
    PermissionPreset {
        id: "workspace_sandboxed",
        label: "Sandboxed workspace",
        description: "Writes and commands allowed inside writable project roots; OS sandbox denies external writes and Studio data access.",
        allow_writes: true,
        sandbox_mode: SandboxMode::WorkspaceWrite,
        approval_policy: ApprovalPolicy::Never,
    },
    PermissionPreset {
        id: "interactive_guarded",
        label: "Interactive guarded",
        description: "OS-sandboxed workspace with explicit user confirmation before edits and commands.",
        allow_writes: true,
        sandbox_mode: SandboxMode::WorkspaceWrite,
        approval_policy: ApprovalPolicy::WritesAndCommands,
    },
    PermissionPreset {
        id: "full_trusted",
        label: "Trusted unsandboxed",
        description: "Direct host execution without OS sandbox or approval prompts.",
        allow_writes: true,
        sandbox_mode: SandboxMode::Unsandboxed,
        approval_policy: ApprovalPolicy::Never,
    },
];

pub fn presets() -> &'static [PermissionPreset] {
    PRESETS
}

pub fn resolve_preset(id: &str) -> Option<&'static PermissionPreset> {
    PRESETS.iter().find(|preset| preset.id == id)
}

pub(crate) async fn presets_api() -> Json<Value> {
    Json(json!({
        "presets": PRESETS,
        "capabilities": capabilities(),
    }))
}

#[cfg(target_os = "linux")]
fn find_in_path(binary: &str) -> Option<PathBuf> {
    let paths = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn capabilities() -> Value {
    #[cfg(target_os = "macos")]
    {
        let bin = Path::new("/usr/bin/sandbox-exec");
        let available = bin.is_file();
        json!({
            "os": "macos",
            "backend": if available { "sandbox-exec" } else { "none" },
            "available": available,
        })
    }
    #[cfg(target_os = "linux")]
    {
        let available = find_in_path("bwrap").is_some();
        json!({
            "os": "linux",
            "backend": if available { "bwrap" } else { "none" },
            "available": available,
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        json!({
            "os": std::env::consts::OS,
            "backend": "none",
            "available": false,
        })
    }
}

fn sbpl_escape_path(path: &Path) -> Result<String> {
    let raw = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("Non-UTF-8 path cannot be used inside sandbox profile"))?;
    if raw.chars().any(|c| c == '"' || c == '\\' || c.is_control()) {
        bail!("Unsafe characters in path for sandbox profile");
    }
    Ok(raw.to_owned())
}

fn expand_path_variants(path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let raw = path.to_path_buf();
    out.push(raw.clone());
    if let Ok(canon) = path.canonicalize() {
        if canon != raw {
            out.push(canon);
        }
    }
    out
}

fn sandbox_rank(mode: SandboxMode) -> u8 {
    match mode {
        SandboxMode::ReadOnly => 0,
        SandboxMode::WorkspaceWrite => 1,
        SandboxMode::Unsandboxed => 2,
    }
}

/// Resolve an optional `sandbox_permissions` tool request against the session's
/// active sandbox mode: weaker or equal requests are accepted as a no-op, while
/// requests that exceed the session's current access level fail closed.
pub(crate) fn resolve_requested_sandbox(
    current: SandboxMode,
    requested: Option<&str>,
) -> Result<SandboxMode> {
    let Some(raw) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(current);
    };
    let req = match raw {
        "read_only" => SandboxMode::ReadOnly,
        "workspace_write" => SandboxMode::WorkspaceWrite,
        "unsandboxed" => SandboxMode::Unsandboxed,
        other => bail!("Unknown sandbox_permissions `{other}`"),
    };
    if sandbox_rank(req) > sandbox_rank(current) {
        bail!("Requested sandbox_permissions `{raw}` exceeds session sandbox `{current:?}`");
    }
    // Weaker or equal requests run cleanly under current permissions as a no-op.
    Ok(current)
}

/// When `root/.git` is a regular gitdir pointer file (linked worktree), return
/// the linked gitdir and its common `.git` dir so sandboxed `git` writes work
/// in `workspace_write` mode without escaping `data_dir`.
pub(crate) fn linked_worktree_git_dirs(root: &Path, data_dir: &Path) -> Vec<PathBuf> {
    let dot_git = root.join(".git");
    if !dot_git.is_file() {
        return Vec::new();
    }
    let Ok(text) = std::fs::read_to_string(&dot_git) else {
        return Vec::new();
    };
    let Some(raw_dir) = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("gitdir:"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return Vec::new();
    };
    let gitdir = {
        let p = PathBuf::from(raw_dir);
        if p.is_absolute() {
            p
        } else {
            root.join(p)
        }
    };
    let canon_data = data_dir
        .canonicalize()
        .unwrap_or_else(|_| data_dir.to_path_buf());
    let mut dirs = Vec::new();
    let mut push_safe = |candidate: PathBuf| {
        let canon = candidate.canonicalize().unwrap_or(candidate);
        if !canon.starts_with(data_dir)
            && !canon.starts_with(&canon_data)
            && canon.exists()
            && !dirs.contains(&canon)
        {
            dirs.push(canon);
        }
    };
    push_safe(gitdir.clone());
    if let Ok(common_raw) = std::fs::read_to_string(gitdir.join("commondir")) {
        let trimmed = common_raw.trim();
        if !trimmed.is_empty() {
            let cp = PathBuf::from(trimmed);
            let resolved = if cp.is_absolute() {
                cp
            } else {
                gitdir.join(cp)
            };
            push_safe(resolved);
        }
    }
    dirs
}

fn expand_writable_roots(writable_roots: &[PathBuf], data_dir: &Path) -> Vec<PathBuf> {
    let mut out = writable_roots.to_vec();
    for root in writable_roots {
        for git_dir in linked_worktree_git_dirs(root, data_dir) {
            if !out.contains(&git_dir) {
                out.push(git_dir);
            }
        }
    }
    out
}

pub(crate) fn build_sbpl_profile(
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    data_dir: &Path,
    allow_loopback_ipc: bool,
) -> Result<String> {
    build_sbpl_profile_with_policy(
        mode,
        writable_roots,
        data_dir,
        allow_loopback_ipc,
        mode != SandboxMode::ReadOnly,
        None,
    )
}

#[cfg(target_os = "macos")]
const STRICT_READ_SYSTEM_ROOTS: &[&str] = &[
    "/System",
    "/bin",
    "/sbin",
    "/usr",
    "/Library",
    "/etc",
    "/private/etc",
    "/dev",
    "/opt/homebrew",
    "/usr/local",
    "/Applications",
];

fn harness_script_root(data_dir: &Path) -> PathBuf {
    data_dir.join("harness/run")
}

fn build_sbpl_profile_with_policy(
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    data_dir: &Path,
    allow_loopback_ipc: bool,
    allow_network: bool,
    readable_roots: Option<&[PathBuf]>,
) -> Result<String> {
    if mode == SandboxMode::Unsandboxed {
        return Ok("(version 1)\n(allow default)\n".into());
    }
    let strict_read = readable_roots.is_some();
    let mut lines = vec![
        "(version 1)".to_string(),
        "(allow default)".to_string(),
        "(deny file-write*)".to_string(),
        "(allow file-write* (literal \"/dev/null\") (literal \"/dev/tty\") (literal \"/dev/ptmx\") (regex #\"^/dev/tty.*\") (regex #\"^/dev/ptys.*\"))".to_string(),
    ];
    if mode == SandboxMode::ReadOnly || !allow_network {
        lines.push("(deny network-outbound)".to_string());
    }
    if strict_read {
        lines.push("(deny file-read*)".to_string());
        // dyld reads the root directory itself while starting every process.
        // This literal does not grant access to any of its children.
        lines.push("(allow file-read* (literal \"/\"))".to_string());
    }
    // Deny Studio data before adding the one deliberate exception for materialized
    // harness scripts. The write denial is repeated last below.
    for variant in expand_path_variants(data_dir) {
        let escaped = sbpl_escape_path(&variant)?;
        lines.push(format!(
            "(deny file-read* file-write* (subpath \"{escaped}\"))"
        ));
    }
    if let Some(roots) = readable_roots {
        #[cfg(target_os = "macos")]
        for root in STRICT_READ_SYSTEM_ROOTS {
            lines.push(format!("(allow file-read* (subpath \"{root}\"))"));
        }
        for root in roots {
            // A project root must never widen access to Studio's own data.
            if root.starts_with(data_dir) {
                continue;
            }
            for variant in expand_path_variants(root) {
                let escaped = sbpl_escape_path(&variant)?;
                lines.push(format!("(allow file-read* (subpath \"{escaped}\"))"));
            }
        }
        for variant in expand_path_variants(&harness_script_root(data_dir)) {
            let escaped = sbpl_escape_path(&variant)?;
            lines.push(format!("(allow file-read* (subpath \"{escaped}\"))"));
        }
    }
    if mode == SandboxMode::WorkspaceWrite {
        for root in expand_writable_roots(writable_roots, data_dir) {
            for variant in expand_path_variants(&root) {
                let escaped = sbpl_escape_path(&variant)?;
                lines.push(format!("(allow file-write* (subpath \"{escaped}\"))"));
            }
        }
    }
    if allow_loopback_ipc {
        lines.push("(allow network-outbound (remote ip \"localhost:*\"))".to_string());
    } else {
        // Keep sandboxed commands away from local services, the Studio API included.
        lines.push("(deny network-outbound (remote ip \"localhost:*\"))".to_string());
    }
    // Writes to Studio data stay denied even below an explicitly writable parent.
    for variant in expand_path_variants(data_dir) {
        let escaped = sbpl_escape_path(&variant)?;
        lines.push(format!("(deny file-write* (subpath \"{escaped}\"))"));
    }
    Ok(lines.join("\n"))
}

/// Variables a spawned command may inherit. Everything else (provider keys,
/// `ALLPAKA_CLUSTER_KEY`, tokens) stays in the Studio process.
const ENV_ALLOW: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TERM",
    "LANG",
    "TMPDIR",
    "TZ",
    // Windows needs these to start most programs at all.
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "TEMP",
    "TMP",
];

fn env_allowed(key: &str) -> bool {
    ENV_ALLOW.iter().any(|k| key.eq_ignore_ascii_case(k)) || key.starts_with("LC_")
}

/// The allowlisted subset of the Studio environment for child processes.
pub(crate) fn child_env() -> Vec<(std::ffi::OsString, std::ffi::OsString)> {
    std::env::vars_os()
        .filter(|(k, _)| k.to_str().is_some_and(env_allowed))
        .collect()
}

pub(crate) fn build_command(
    program: &str,
    args: &[String],
    cwd: &Path,
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    data_dir: &Path,
    allow_loopback_ipc: bool,
) -> Result<tokio::process::Command> {
    build_command_with_policy(
        program,
        args,
        cwd,
        mode,
        writable_roots,
        data_dir,
        allow_loopback_ipc,
        mode != SandboxMode::ReadOnly,
        None,
    )
}

fn configure_strict_temp(
    cmd: &mut tokio::process::Command,
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    strict_read: bool,
) -> Result<()> {
    if strict_read && mode == SandboxMode::WorkspaceWrite {
        if let Some(root) = writable_roots.first() {
            let temp = root.join(".allpaka-tmp");
            std::fs::create_dir_all(&temp)?;
            cmd.env("TMPDIR", temp);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_command_with_policy(
    program: &str,
    args: &[String],
    cwd: &Path,
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    data_dir: &Path,
    allow_loopback_ipc: bool,
    allow_network: bool,
    readable_roots: Option<&[PathBuf]>,
) -> Result<tokio::process::Command> {
    if mode == SandboxMode::Unsandboxed {
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args)
            .current_dir(cwd)
            .env_clear()
            .envs(child_env());
        return Ok(cmd);
    }

    #[cfg(target_os = "macos")]
    {
        let bin = Path::new("/usr/bin/sandbox-exec");
        if !bin.is_file() {
            bail!("Sandbox mode {mode:?} requested, but /usr/bin/sandbox-exec is unavailable");
        }
        let profile = build_sbpl_profile_with_policy(
            mode,
            writable_roots,
            data_dir,
            allow_loopback_ipc,
            allow_network,
            readable_roots,
        )?;
        let mut cmd = tokio::process::Command::new(bin);
        cmd.arg("-p")
            .arg(profile)
            .arg(program)
            .args(args)
            .current_dir(cwd)
            .env_clear()
            .envs(child_env());
        configure_strict_temp(&mut cmd, mode, writable_roots, readable_roots.is_some())?;
        Ok(cmd)
    }

    #[cfg(target_os = "linux")]
    {
        let bwrap = find_in_path("bwrap").ok_or_else(|| {
            anyhow::anyhow!("Sandbox mode {mode:?} requested, but `bwrap` is not installed on PATH")
        })?;
        let mut cmd = tokio::process::Command::new(bwrap);
        if readable_roots.is_none() {
            cmd.arg("--ro-bind").arg("/").arg("/");
        } else {
            for root in ["/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt"] {
                if Path::new(root).exists() {
                    cmd.arg("--ro-bind").arg(root).arg(root);
                }
            }
            let mut bind_read = |root: &Path| -> Result<()> {
                if root.starts_with(data_dir) || !root.exists() {
                    return Ok(());
                }
                let canon = root.canonicalize()?;
                let path = canon
                    .to_str()
                    .context("Non-UTF-8 path cannot be used inside Linux sandbox")?;
                cmd.args(["--ro-bind", path, path]);
                Ok(())
            };
            for root in readable_roots.unwrap_or(&[]) {
                bind_read(root)?;
            }
        }
        cmd.args([
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--die-with-parent",
            "--unshare-pid",
        ]);
        if !allow_loopback_ipc && (mode == SandboxMode::ReadOnly || !allow_network) {
            cmd.arg("--unshare-net");
        }
        if mode == SandboxMode::WorkspaceWrite {
            for root in expand_writable_roots(writable_roots, data_dir) {
                if let Ok(canon) = root.canonicalize() {
                    if let Some(s) = canon.to_str() {
                        cmd.args(["--bind", s, s]);
                    }
                }
            }
        }
        if let Ok(canon_data) = data_dir.canonicalize() {
            if let Some(s) = canon_data.to_str() {
                cmd.args(["--tmpfs", s]);
            }
        }
        if readable_roots.is_some() {
            if let Ok(scripts) = harness_script_root(data_dir).canonicalize() {
                if let Some(s) = scripts.to_str() {
                    cmd.args(["--ro-bind", s, s]);
                }
            }
        }
        cmd.arg("--")
            .arg(program)
            .args(args)
            .current_dir(cwd)
            .env_clear()
            .envs(child_env());
        configure_strict_temp(&mut cmd, mode, writable_roots, readable_roots.is_some())?;
        return Ok(cmd);
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (
            program,
            args,
            cwd,
            writable_roots,
            data_dir,
            allow_loopback_ipc,
            allow_network,
            readable_roots,
        );
        bail!(
            "Sandbox mode {mode:?} is not supported on OS `{}` (fail-closed)",
            std::env::consts::OS
        );
    }
}

/// Convert `build_command` parameters into a wrapped `(program, args)` pair so callers such
/// as interactive PTY spawning can invoke the sandboxed command directly via `Command` or `execvp`.
pub(crate) fn sandbox_argv(
    program: &str,
    args: &[String],
    mode: SandboxMode,
    writable_roots: &[PathBuf],
    data_dir: &Path,
    allow_loopback_ipc: bool,
) -> Result<(String, Vec<String>)> {
    if mode == SandboxMode::Unsandboxed {
        return Ok((program.to_owned(), args.to_vec()));
    }
    #[cfg(target_os = "macos")]
    {
        if !Path::new("/usr/bin/sandbox-exec").is_file() {
            bail!("Sandbox mode {mode:?} requested, but /usr/bin/sandbox-exec is unavailable");
        }
        let profile = build_sbpl_profile(mode, writable_roots, data_dir, allow_loopback_ipc)?;
        let mut wrapped = vec!["-p".into(), profile, program.to_owned()];
        wrapped.extend(args.iter().cloned());
        Ok(("/usr/bin/sandbox-exec".into(), wrapped))
    }
    #[cfg(target_os = "linux")]
    {
        let bwrap = find_in_path("bwrap").ok_or_else(|| {
            anyhow::anyhow!("Sandbox mode {mode:?} requested, but `bwrap` is not installed on PATH")
        })?;
        let mut wrapped = vec![
            "--ro-bind".into(),
            "/".into(),
            "/".into(),
            "--dev".into(),
            "/dev".into(),
            "--proc".into(),
            "/proc".into(),
            "--die-with-parent".into(),
            "--unshare-pid".into(),
        ];
        if mode == SandboxMode::ReadOnly && !allow_loopback_ipc {
            wrapped.push("--unshare-net".into());
        } else if mode == SandboxMode::WorkspaceWrite {
            for root in expand_writable_roots(writable_roots, data_dir) {
                if let Ok(canon) = root.canonicalize() {
                    if let Some(s) = canon.to_str() {
                        wrapped.extend(["--bind".into(), s.to_owned(), s.to_owned()]);
                    }
                }
            }
        }
        if let Ok(canon_data) = data_dir.canonicalize() {
            if let Some(s) = canon_data.to_str() {
                wrapped.extend(["--tmpfs".into(), s.to_owned()]);
            }
        }
        wrapped.push("--".into());
        wrapped.push(program.to_owned());
        wrapped.extend(args.iter().cloned());
        return Ok((bwrap.to_string_lossy().into_owned(), wrapped));
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (program, args, writable_roots, data_dir, allow_loopback_ipc);
        bail!("Sandbox mode {mode:?} is not supported on this OS")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn child_env_drops_secrets() {
        for key in ["PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR"] {
            assert!(env_allowed(key), "{key}");
        }
        for key in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "GITHUB_TOKEN",
            "ALLPAKA_CLUSTER_KEY",
            "ALLPAKA_STUDIO_TOKEN",
            "AWS_SECRET_ACCESS_KEY",
        ] {
            assert!(!env_allowed(key), "{key}");
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn spawned_commands_do_not_see_provider_keys() {
        let out = build_command(
            "/usr/bin/env",
            &[],
            Path::new("/"),
            SandboxMode::Unsandboxed,
            &[],
            Path::new("/nonexistent"),
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            text.lines().all(|l| {
                let key = l.split('=').next().unwrap_or("");
                env_allowed(key)
            }),
            "{text}"
        );
    }

    #[test]
    fn sbpl_profile_protects_data_dir_and_scopes_writes() {
        let profile = build_sbpl_profile(
            SandboxMode::WorkspaceWrite,
            &[PathBuf::from("/tmp/work")],
            Path::new("/tmp/studio-data"),
            false,
        )
        .unwrap();
        assert!(profile.contains("(deny file-write*)"));
        assert!(profile.contains("(allow file-write* (subpath \"/tmp/work\"))"));
        assert!(profile.contains("(deny file-read* file-write* (subpath \"/tmp/studio-data\"))"));
        assert!(profile.contains("(deny network-outbound (remote ip \"localhost:*\"))"));
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn macos_sandbox_exec_enforces_write_bounds_and_hides_data_dir() {
        let base =
            std::env::temp_dir().join(format!("allpaka-sbx-{}", crate::evaluation::new_id()));
        let work = base.join("writable");
        let ro = base.join("readonly");
        let data = base.join("data");
        std::fs::create_dir_all(&work).unwrap();
        std::fs::create_dir_all(&ro).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(data.join("secret.txt"), "top-secret").unwrap();
        let work_c = work.canonicalize().unwrap();
        let ro_c = ro.canonicalize().unwrap();
        let data_c = data.canonicalize().unwrap();

        // WorkspaceWrite allows writing to `work`, forbids `ro`, and forbids reading `data`.
        let cmd_ok = build_command(
            "/bin/sh",
            &[
                "-c".into(),
                format!(
                    "echo ok > '{}/a.txt' && cat '{}/a.txt'",
                    work_c.display(),
                    work_c.display()
                ),
            ],
            &work_c,
            SandboxMode::WorkspaceWrite,
            std::slice::from_ref(&work_c),
            &data_c,
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(
            cmd_ok.status.success(),
            "writable root write failed: {}",
            String::from_utf8_lossy(&cmd_ok.stderr)
        );
        assert_eq!(
            std::fs::read_to_string(work_c.join("a.txt"))
                .unwrap()
                .trim(),
            "ok"
        );

        let cmd_ro_write = build_command(
            "/bin/sh",
            &["-c".into(), format!("touch '{}/pwned'", ro_c.display())],
            &work_c,
            SandboxMode::WorkspaceWrite,
            std::slice::from_ref(&work_c),
            &data_c,
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cmd_ro_write.status.success());
        assert!(!ro_c.join("pwned").exists());

        let cmd_secret_read = build_command(
            "/bin/sh",
            &[
                "-c".into(),
                format!("cat '{}/secret.txt'", data_c.display()),
            ],
            &work_c,
            SandboxMode::WorkspaceWrite,
            std::slice::from_ref(&work_c),
            &data_c,
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cmd_secret_read.status.success());
        assert!(!String::from_utf8_lossy(&cmd_secret_read.stdout).contains("top-secret"));

        // ReadOnly forbids writing even inside `work`.
        let cmd_readonly = build_command(
            "/bin/sh",
            &["-c".into(), format!("touch '{}/blocked'", work_c.display())],
            &work_c,
            SandboxMode::ReadOnly,
            std::slice::from_ref(&work_c),
            &data_c,
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cmd_readonly.status.success());
        assert!(!work_c.join("blocked").exists());

        // WorkspaceWrite cannot reach services on loopback.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let cmd_loopback = build_command(
            "/usr/bin/nc",
            &[
                "-z".into(),
                "-w".into(),
                "2".into(),
                "127.0.0.1".into(),
                port.to_string(),
            ],
            &work_c,
            SandboxMode::WorkspaceWrite,
            std::slice::from_ref(&work_c),
            &data_c,
            false,
        )
        .unwrap()
        .output()
        .await
        .unwrap();
        assert!(!cmd_loopback.status.success());
        drop(listener);

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn weaker_sandbox_permissions_are_noop_and_stronger_fail_closed() {
        assert_eq!(
            resolve_requested_sandbox(SandboxMode::Unsandboxed, Some("read_only")).unwrap(),
            SandboxMode::Unsandboxed
        );
        assert_eq!(
            resolve_requested_sandbox(SandboxMode::WorkspaceWrite, Some("read_only")).unwrap(),
            SandboxMode::WorkspaceWrite
        );
        assert_eq!(
            resolve_requested_sandbox(SandboxMode::ReadOnly, None).unwrap(),
            SandboxMode::ReadOnly
        );
        assert!(resolve_requested_sandbox(SandboxMode::ReadOnly, Some("workspace_write")).is_err());
        assert!(
            resolve_requested_sandbox(SandboxMode::WorkspaceWrite, Some("unsandboxed")).is_err()
        );
    }

    #[test]
    fn linked_worktree_git_dirs_resolves_gitdir_and_commondir_outside_data() {
        let base =
            std::env::temp_dir().join(format!("allpaka-sbx-wt-{}", crate::storage::now_ms()));
        let common = base.join("main-git");
        let wt_git = common.join("worktrees").join("wt1");
        let wt_root = base.join("wt1");
        let data = base.join("data");
        std::fs::create_dir_all(&wt_git).unwrap();
        std::fs::create_dir_all(&wt_root).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        std::fs::write(wt_git.join("commondir"), "../..\n").unwrap();
        std::fs::write(
            wt_root.join(".git"),
            format!("gitdir: {}\n", wt_git.display()),
        )
        .unwrap();

        let dirs = linked_worktree_git_dirs(&wt_root, &data);
        assert!(dirs.contains(&wt_git.canonicalize().unwrap()), "{dirs:?}");
        assert!(dirs.contains(&common.canonicalize().unwrap()), "{dirs:?}");
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn strict_profile_controls_network_and_read_exceptions() {
        let data = Path::new("/tmp/studio-data");
        let roots = [PathBuf::from("/tmp/work")];
        let offline = build_sbpl_profile_with_policy(
            SandboxMode::WorkspaceWrite,
            &roots,
            data,
            false,
            false,
            Some(&roots),
        )
        .unwrap();
        assert!(offline.contains("(deny network-outbound)"));
        assert!(offline.contains("(deny file-read*)"));
        assert!(offline.contains("(allow file-read* (subpath \"/tmp/work\"))"));
        assert!(offline.contains("(allow file-read* (subpath \"/tmp/studio-data/harness/run\"))"));
        let online = build_sbpl_profile_with_policy(
            SandboxMode::WorkspaceWrite,
            &roots,
            data,
            false,
            true,
            Some(&roots),
        )
        .unwrap();
        assert!(!online.contains("(deny network-outbound)\n"));
        assert!(online.contains("(deny network-outbound (remote ip \"localhost:*\"))"));
    }

    #[cfg(target_os = "macos")]
    async fn strict_command(work: &Path, data: &Path, script: String) -> std::process::Output {
        let roots = vec![work.to_path_buf()];
        build_command_with_policy(
            "/bin/sh",
            &["-c".into(), script],
            work,
            SandboxMode::WorkspaceWrite,
            &roots,
            data,
            false,
            false,
            Some(&roots),
        )
        .unwrap()
        .output()
        .await
        .unwrap()
    }

    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn strict_probe_sandbox_denies_host_reads_writes_and_symlink_escapes() {
        let base =
            std::env::temp_dir().join(format!("allpaka-strict-{}", crate::evaluation::new_id()));
        let work = base.join("work");
        let outside = base.join("outside");
        let data = base.join("data");
        let scripts = data.join("harness/run/tree");
        for dir in [&work, &outside, &scripts] {
            std::fs::create_dir_all(dir).unwrap();
        }
        std::fs::write(outside.join("secret.txt"), "host-secret").unwrap();
        std::fs::write(data.join("secret.txt"), "studio-secret").unwrap();
        std::fs::write(scripts.join("ok.sh"), "echo script-ok").unwrap();
        std::os::unix::fs::symlink(&outside, work.join("escape")).unwrap();
        let work = work.canonicalize().unwrap();
        let outside = outside.canonicalize().unwrap();
        let data = data.canonicalize().unwrap();
        let scripts = scripts.canonicalize().unwrap();

        let allowed = strict_command(
            &work,
            &data,
            format!(
                "printf ok > '{}/result' && cat '{}/result' && cat '{}/ok.sh'",
                work.display(),
                work.display(),
                scripts.display()
            ),
        )
        .await;
        assert!(
            allowed.status.success(),
            "status={:?} stdout={} stderr={}",
            allowed.status.code(),
            String::from_utf8_lossy(&allowed.stdout),
            String::from_utf8_lossy(&allowed.stderr)
        );
        assert!(String::from_utf8_lossy(&allowed.stdout).contains("script-ok"));

        for script in [
            format!("cat '{}/secret.txt'", outside.display()),
            format!("cat '{}/secret.txt'", data.display()),
            format!("cat '{}/escape/secret.txt'", work.display()),
            format!("touch '{}/blocked'", outside.display()),
            format!("touch '{}/blocked'", scripts.display()),
        ] {
            let output = strict_command(&work, &data, script).await;
            assert!(
                !output.status.success(),
                "sandbox allowed a forbidden operation"
            );
        }
        assert!(!outside.join("blocked").exists());
        assert!(!scripts.join("blocked").exists());

        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let network = strict_command(
            &work,
            &data,
            format!("/usr/bin/nc -z -w 1 127.0.0.1 {port}"),
        )
        .await;
        assert!(!network.status.success());
        drop(listener);
        let _ = std::fs::remove_dir_all(&base);
    }
}
