//! Launch the separately packaged desktop host without linking a window
//! toolkit into the CLI, inference server or worker.
use anyhow::{ensure, Context, Result};
use std::{net::SocketAddr, path::PathBuf, process::Command};

pub struct Window {
    pub bind: SocketAddr,
    pub workspace: PathBuf,
    pub data_dir: Option<PathBuf>,
    pub client: bool,
    pub coordinator: bool,
    pub team: Option<String>,
    pub model_port: Option<u16>,
}

fn program() -> Result<PathBuf> {
    if let Some(value) = std::env::var_os("ALLPAKA_STUDIO_BIN") {
        return Ok(value.into());
    }
    let exe = std::env::current_exe()?;
    #[cfg(target_os = "macos")]
    {
        let bundle = exe
            .with_file_name("Allpaka Studio.app")
            .join("Contents/MacOS/allpaka-studio");
        if bundle.is_file() {
            return Ok(bundle);
        }
    }
    #[cfg(target_os = "windows")]
    {
        let packaged = exe.with_file_name("Allpaka Studio.exe");
        if packaged.is_file() {
            return Ok(packaged);
        }
    }
    Ok(exe.with_file_name(format!("allpaka-studio{}", std::env::consts::EXE_SUFFIX)))
}

pub fn run(opts: Window) -> Result<()> {
    ensure!(
        opts.bind.ip().is_loopback(),
        "Studio UI requires a loopback bind address"
    );
    let program = program()?;
    ensure!(program.is_absolute()&&program.is_file(),
        "Install Allpaka Studio next to allpaka or set ALLPAKA_STUDIO_BIN to its absolute path. From source, run bash scripts/build-studio.sh");
    let mut cmd = Command::new(&program);
    cmd.arg("--bind")
        .arg(opts.bind.to_string())
        .arg("--workspace")
        .arg(opts.workspace);
    if let Some(dir) = opts.data_dir {
        cmd.arg("--data-dir").arg(dir);
    }
    if let Some(port) = opts.model_port {
        cmd.arg("--model-port").arg(port.to_string());
    }
    if let Some(team) = opts.team {
        cmd.arg("--team").arg(team);
    }
    if opts.client {
        cmd.arg("--client");
    }
    if opts.coordinator {
        cmd.arg("--coordinator");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cmd.exec()).with_context(|| format!("cannot start {}", program.display()))
    }
    #[cfg(not(unix))]
    {
        let status = cmd
            .status()
            .with_context(|| format!("cannot start {}", program.display()))?;
        ensure!(status.success(), "Allpaka Studio exited with {status}");
        Ok(())
    }
}
