//! Shell command execution for the command tool, OS sandbox wrapping,
//! output spill handling, and MCP tool lookup.

use crate::{sandbox, spill, *};

pub(crate) fn mcp_lookup(app: &App, name: &str) -> Option<(Arc<mcp::Client>, String)> {
    let registry = app
        .plugins
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (id, state) in registry.iter() {
        let prefix = format!("mcp_{id}_");
        if let Some(tool) = name.strip_prefix(&prefix) {
            return state
                .client
                .as_ref()
                .map(|client| (client.clone(), tool.to_string()));
        }
    }
    None
}

pub(crate) struct ExecContext<'a> {
    pub(crate) data: Option<&'a std::path::Path>,
    pub(crate) session_id: Option<&'a str>,
    pub(crate) sandbox_mode: sandbox::SandboxMode,
    pub(crate) writable_roots: &'a [std::path::PathBuf],
    pub(crate) allow_loopback_ipc: bool,
    pub(crate) allow_network: bool,
    /// `Some` enables strict probe reads; `None` preserves normal Studio access.
    pub(crate) readable_roots: Option<Vec<std::path::PathBuf>>,
}

impl<'a> Default for ExecContext<'a> {
    fn default() -> Self {
        Self {
            data: None,
            session_id: None,
            sandbox_mode: sandbox::SandboxMode::Unsandboxed,
            writable_roots: &[],
            allow_loopback_ipc: false,
            allow_network: true,
            readable_roots: None,
        }
    }
}

pub(crate) async fn execute_command_ctx(
    cwd: &std::path::Path,
    args: &Value,
    ctx: &ExecContext<'_>,
) -> Result<Value> {
    let command = args["command"].as_str().context("command is required")?;
    if command.trim().is_empty() {
        bail!("command must not be empty");
    }
    let timeout_secs = args["timeout"].as_u64().unwrap_or(30).clamp(1, 120);
    let &(program, flag) = crate::shell::program();
    let prog_args = vec![flag.to_string(), command.to_string()];

    let data_fallback = std::path::Path::new("/nonexistent");
    let data_dir = ctx.data.unwrap_or(data_fallback);
    let cmd = sandbox::build_command_with_policy(
        program,
        &prog_args,
        cwd,
        ctx.sandbox_mode,
        ctx.writable_roots,
        data_dir,
        ctx.allow_loopback_ipc,
        ctx.allow_network,
        ctx.readable_roots.as_deref(),
    )?;
    let output = run_bounded(cmd, None, std::time::Duration::from_secs(timeout_secs)).await?;

    let stdout_raw = String::from_utf8_lossy(&output.stdout);
    let stderr_raw = String::from_utf8_lossy(&output.stderr);
    let (stdout, stdout_spill_id, stdout_truncated, _) = spill::truncate_or_spill(
        ctx.data,
        ctx.session_id,
        "cmd_stdout",
        &stdout_raw,
        spill::DEFAULT_INLINE_LIMIT,
    );
    let (stderr, stderr_spill_id, stderr_truncated, _) = spill::truncate_or_spill(
        ctx.data,
        ctx.session_id,
        "cmd_stderr",
        &stderr_raw,
        spill::DEFAULT_INLINE_LIMIT,
    );
    let mut result = json!({
        "exit_code": output.status.code(),
        "stdout": stdout,
        "stderr": stderr,
    });
    if stdout_truncated || stderr_truncated || output.truncated {
        result["truncated"] = json!(true);
    }
    if let Some(id) = stdout_spill_id {
        result["stdout_spill_id"] = json!(id);
    }
    if let Some(id) = stderr_spill_id {
        result["stderr_spill_id"] = json!(id);
    }
    Ok(result)
}

/// Most bytes kept from each of a child's stdout and stderr; the rest is
/// drained and dropped so the child never blocks on a full pipe.
const CAPTURE_LIMIT: usize = 8 << 20;

#[derive(Debug)]
pub(crate) struct BoundedOutput {
    pub(crate) status: std::process::ExitStatus,
    pub(crate) stdout: Vec<u8>,
    pub(crate) stderr: Vec<u8>,
    pub(crate) truncated: bool,
}

async fn read_capped<R: tokio::io::AsyncRead + Unpin>(mut reader: R) -> (Vec<u8>, bool) {
    use tokio::io::AsyncReadExt;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let room = CAPTURE_LIMIT.saturating_sub(buf.len());
                truncated |= n > room;
                buf.extend_from_slice(&chunk[..n.min(room)]);
            }
        }
    }
    (buf, truncated)
}

/// Kill the whole process group led by `pid`, so a timeout also stops what
/// the shell started.
fn kill_group(pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(pid) = pid.and_then(|p| i32::try_from(p).ok()) {
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}

struct ProcessGroupGuard {
    pid: Option<u32>,
    armed: bool,
}

impl ProcessGroupGuard {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for ProcessGroupGuard {
    fn drop(&mut self) {
        if self.armed {
            kill_group(self.pid);
        }
    }
}

/// Spawn `cmd` in its own process group, feed `stdin`, keep at most
/// `CAPTURE_LIMIT` bytes of each output stream, and kill the group on timeout
/// or cancellation of the future.
pub(crate) async fn run_bounded(
    mut cmd: tokio::process::Command,
    stdin: Option<Vec<u8>>,
    timeout: std::time::Duration,
) -> Result<BoundedOutput> {
    use std::process::Stdio;
    use tokio::io::AsyncWriteExt;
    cmd.stdin(if stdin.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped())
    .kill_on_drop(true);
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = cmd.spawn().context("Failed to execute command")?;
    let pid = child.id();
    let mut group = ProcessGroupGuard { pid, armed: true };
    if let (Some(data), Some(mut writer)) = (stdin, child.stdin.take()) {
        tokio::spawn(async move {
            let _ = writer.write_all(&data).await;
        });
    }
    let stdout = child.stdout.take().context("No stdout")?;
    let stderr = child.stderr.take().context("No stderr")?;
    let work = async {
        let ((out, t1), (err, t2)) = tokio::join!(read_capped(stdout), read_capped(stderr));
        let status = child.wait().await;
        (out, err, t1 || t2, status)
    };
    match tokio::time::timeout(timeout, work).await {
        Ok((stdout, stderr, truncated, status)) => {
            // Disarm only once the child is known to be reaped: if `wait`
            // failed the process group may still be alive, and the guard is
            // what kills the grandchildren.
            let status = status?;
            group.disarm();
            Ok(BoundedOutput {
                status,
                stdout,
                stderr,
                truncated,
            })
        }
        Err(_) => {
            kill_group(pid);
            let _ = child.wait().await;
            group.disarm();
            bail!("Command timed out")
        }
    }
}

pub(crate) fn truncate_output(bytes: &[u8]) -> String {
    const MAX: usize = 131072;
    let text = String::from_utf8_lossy(bytes);
    if text.len() <= MAX {
        text.into_owned()
    } else {
        let cut = spill::floor_char_boundary(&text, MAX);
        format!("{}… [truncated {} bytes]", &text[..cut], text.len() - cut)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn delayed_marker(marker: &std::path::Path) -> tokio::process::Command {
        let &(shell, flag) = crate::shell::program();
        let mut command = tokio::process::Command::new(shell);
        command.arg(flag).arg(format!(
            "(sleep 1; printf survived > '{}') & wait",
            marker.display()
        ));
        command
    }

    #[tokio::test]
    async fn timeout_kills_shell_and_grandchildren() {
        let dir =
            std::env::temp_dir().join(format!("allpaka-timeout-{}", crate::evaluation::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("marker");
        let result = run_bounded(
            delayed_marker(&marker),
            None,
            std::time::Duration::from_millis(100),
        )
        .await;
        assert!(result.unwrap_err().to_string().contains("timed out"));
        tokio::time::sleep(std::time::Duration::from_millis(1_300)).await;
        assert!(!marker.exists(), "a grandchild survived the timeout");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[tokio::test]
    async fn cancellation_kills_shell_and_grandchildren() {
        let dir =
            std::env::temp_dir().join(format!("allpaka-cancel-{}", crate::evaluation::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let marker = dir.join("marker");
        let task = tokio::spawn(run_bounded(
            delayed_marker(&marker),
            None,
            std::time::Duration::from_secs(30),
        ));
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        assert!(
            !task.is_finished(),
            "the command exited on its own, so cancelling it proves nothing"
        );
        task.abort();
        let _ = task.await;
        tokio::time::sleep(std::time::Duration::from_millis(1_300)).await;
        assert!(!marker.exists(), "a grandchild survived cancellation");
        let _ = std::fs::remove_dir_all(dir);
    }
}
