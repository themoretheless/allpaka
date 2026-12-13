//! Shared options and GGUF discovery. The inference CLI has no GUI dependency.
use clap::Args;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

pub use allpaka_gguf::{local_file_key, split_paths};
pub mod discovery;

#[derive(Args, Clone, Debug)]
pub struct Options {
    /// Directory for completed models and resumable downloads (default ~/.allpaka/models).
    #[arg(long)]
    pub directory: Option<PathBuf>,
    /// Additional read-only GGUF folders, including local Ollama stores. Repeatable.
    #[arg(long, value_name = "PATH")]
    pub library: Vec<PathBuf>,
    /// Register a trusted HTTPS repository as name=https://host/path/index.json. Repeatable.
    #[arg(long, value_name = "NAME=URL")]
    pub repository: Vec<String>,
    /// Local Allpaka serve endpoint used to identify running models.
    #[arg(long, default_value="127.0.0.1:8099", value_parser=local_server)]
    pub server: SocketAddr,
    /// Validate the catalog and render tree without opening a window.
    #[arg(long, group = "mode")]
    pub check: bool,
    /// Expose the model tools over MCP stdio (JSON-RPC).
    #[arg(long, group = "mode")]
    pub mcp: bool,
    /// Expose Code Mode over MCP stdio, advertising only search and execute.
    #[arg(long, group = "mode")]
    pub code_mode: bool,
    /// Run a Code Mode JSON plan. Pass - to read it from stdin.
    #[arg(long, group = "mode", value_name = "JSON")]
    pub execute: Option<String>,
    /// Call a single model tool and print JSON.
    #[arg(long, group = "mode", value_name = "TOOL")]
    pub call: Option<String>,
    /// Tool arguments for --call. Pass - to read them from stdin.
    #[arg(long, requires = "call", value_name = "JSON")]
    pub json: Option<String>,
    /// Test a local model with the real engine, tokenizer, prefill and decode.
    #[arg(long, group = "mode", value_name = "FILE")]
    pub probe: Option<PathBuf>,
}

fn local_server(value: &str) -> Result<SocketAddr, String> {
    value
        .parse::<SocketAddr>()
        .ok()
        .filter(|s| s.ip().is_loopback() && s.port() != 0)
        .ok_or_else(|| "expected a loopback address such as 127.0.0.1:8099".into())
}

pub fn default_directory() -> Option<PathBuf> {
    std::env::home_dir().map(|home| home.join(".allpaka").join("models"))
}

impl Options {
    pub fn root(&self) -> Option<PathBuf> {
        self.directory.clone().or_else(default_directory)
    }
    pub fn libraries(&self) -> Vec<PathBuf> {
        let mut roots = self.library.clone();
        if self.directory.is_none() {
            roots.extend(default_libraries());
        }
        roots
    }
}

/// Additional local libraries shared by the desktop app and the download manager.
pub fn default_libraries() -> Vec<PathBuf> {
    let mut roots = vec![PathBuf::from("models")];
    if let Some(home) = std::env::home_dir() {
        roots.extend(
            [
                ".cache/huggingface/hub",
                ".cache/modelscope/hub/models",
                ".lmstudio/models",
                ".ollama/models",
            ]
            .map(|p| home.join(p)),
        );
    }
    for var in ["HF_HUB_CACHE", "MODELSCOPE_CACHE", "OLLAMA_MODELS"] {
        if let Some(path) = std::env::var_os(var).filter(|p| Path::new(p).is_absolute()) {
            roots.push(path.into());
        }
    }
    roots
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        options: Options,
    }

    fn options() -> Options {
        Options {
            directory: None,
            library: Vec::new(),
            repository: Vec::new(),
            server: "127.0.0.1:8099".parse().unwrap(),
            check: false,
            mcp: false,
            code_mode: false,
            execute: None,
            call: None,
            json: None,
            probe: None,
        }
    }

    #[test]
    fn the_server_option_stays_on_loopback() {
        assert!(local_server("127.0.0.1:8099").is_ok());
        assert!(local_server("[::1]:8099").is_ok());
        for rejected in [
            "0.0.0.0:8099",
            "192.168.1.5:8099",
            "127.0.0.1:0",
            "localhost:8099",
            "127.0.0.1",
        ] {
            assert!(local_server(rejected).is_err(), "accepted {rejected}");
        }
    }

    #[test]
    fn an_explicit_directory_replaces_the_default_library_set() {
        let explicit = PathBuf::from("/tmp/allpaka-models");
        let mut options = options();
        options.directory = Some(explicit.clone());
        options.library = vec![PathBuf::from("/tmp/one"), PathBuf::from("/tmp/two")];
        assert_eq!(options.root(), Some(explicit));
        assert_eq!(
            options.libraries(),
            vec![PathBuf::from("/tmp/one"), PathBuf::from("/tmp/two")]
        );
    }

    #[test]
    fn one_mode_at_a_time_and_json_requires_a_call() {
        assert!(Cli::try_parse_from(["m", "--check"]).is_ok());
        assert!(Cli::try_parse_from(["m", "--mcp"]).is_ok());
        assert!(Cli::try_parse_from(["m", "--code-mode"]).is_ok());
        assert!(Cli::try_parse_from(["m", "--check", "--mcp"]).is_err());
        assert!(Cli::try_parse_from(["m", "--check", "--probe", "a.gguf"]).is_err());
        assert!(Cli::try_parse_from(["m", "--json", "{}"]).is_err());
        assert!(Cli::try_parse_from(["m", "--call", "list", "--json", "{}"]).is_ok());
        assert!(Cli::try_parse_from(["m", "--server", "0.0.0.0:1"]).is_err());
    }
}
