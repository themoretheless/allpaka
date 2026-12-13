//! Keep the Forma native window stack out of the inference binary.
use allpaka_model_hub::Options;
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

fn launch(program: &Path, args: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>) -> Command {
    let mut command = Command::new(program);
    command.args(args);
    command
}

pub(crate) fn run(options: Options) -> Result<()> {
    if let Some(model) = options.probe {
        return crate::serve::probe_model(&model);
    }
    let engine = std::env::current_exe()?;
    let program = match std::env::var_os("ALLPAKA_MODEL_MANAGER") {
        Some(path) => PathBuf::from(path),
        None => engine.with_file_name(format!(
            "allpaka-model-manager{}",
            std::env::consts::EXE_SUFFIX
        )),
    };
    ensure!(
        program.is_file() && program.is_absolute(),
        "Install allpaka-model-manager next to allpaka or set ALLPAKA_MODEL_MANAGER to its absolute path. From the source tree, run bash scripts/build-model-manager.sh"
    );
    // Forward clap-validated arguments verbatim, including non-UTF-8 directory names.
    let mut command = launch(&program, std::env::args_os().skip(2));
    command.env("ALLPAKA_ENGINE_BIN", engine);
    // An MCP host can kill its child at any time. Do not orphan the manager.
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(command.exec()).with_context(|| format!("cannot start {}", program.display()))
    }
    #[cfg(not(unix))]
    {
        let status = command
            .status()
            .with_context(|| format!("cannot start {}", program.display()))?;
        ensure!(status.success(), "model manager exited with {status}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passes_the_directory_as_one_literal_argument() {
        let program = Path::new("allpaka-model-manager");
        let args = [
            "--mcp",
            "--directory",
            "a folder & more",
            "--library",
            "one / two",
        ];
        let command = launch(program, args);
        assert_eq!(command.get_program(), program);
        assert_eq!(command.get_args().collect::<Vec<_>>(), args);
    }
}
