//! Standalone Forma Studio client for Allpaka's GGUF library.
mod api;
mod catalog;
mod control;
mod health;
mod library;
mod queue;
mod sources;
mod storage;
mod transfer;
mod view;

#[cfg(test)]
mod tests;
#[cfg(feature = "native")]
mod window;

use allpaka_model_hub::Options;
use clap::Parser;
pub use view::DownloadsVm;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    #[command(flatten)]
    options: Options,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse().options;
    if let Some(path) = args.probe {
        let status = std::process::Command::new(health::engine()?)
            .args(["models", "--probe"])
            .arg(path)
            .status()?;
        anyhow::ensure!(status.success(), "Model probe failed");
        return Ok(());
    }
    let client = control::Client::open(&args)?;
    if args.mcp || args.code_mode || args.execute.is_some() || args.call.is_some() {
        return api::run(&args, client);
    }
    if args.check {
        let vm = DownloadsVm::connect(client, || {})?;
        let mut form = view::Downloads::new(vm).map_err(anyhow::Error::msg)?;
        let runtime = form.runtime().map_err(anyhow::Error::msg)?;
        println!(
            "{} GGUF · {} Forma controls · {}×{}",
            catalog::bundled()?.len(),
            runtime.control_count(),
            runtime.render_width(),
            runtime.render_height()
        );
        return Ok(());
    }
    #[cfg(feature = "native")]
    return window::run(client);
    #[cfg(not(feature = "native"))]
    anyhow::bail!("Rebuild with the native feature to open the window")
}
