//! Allpaka Studio desktop host. The UI is the local Studio application,
//! with the same state, origin checks and APIs as the CLI.
#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use allpaka_chat::{DesktopWindow, StudioOptions};
use anyhow::{bail, Context, Result};
use clap::Parser;
use std::{net::SocketAddr, path::PathBuf, sync::mpsc, time::Duration};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    window::WindowBuilder,
};
use tokio::sync::oneshot;
use wry::{NewWindowResponse, WebContext, WebViewBuilder};

#[derive(Parser)]
#[command(version, about = "Open Allpaka Studio in its own window")]
struct Options {
    /// Use an already running Studio on this computer (loopback only).
    #[arg(long, conflicts_with_all = ["workspace", "data_dir", "bind", "model_port"])]
    connect: Option<SocketAddr>,
    /// Local UI port. A free port is selected by default.
    #[arg(long, default_value = "127.0.0.1:0")]
    bind: SocketAddr,
    #[arg(long)]
    workspace: Option<PathBuf>,
    #[arg(long)]
    data_dir: Option<PathBuf>,
    /// Port of a local Allpaka model server.
    #[arg(long,value_parser=clap::value_parser!(u16).range(1..))]
    model_port: Option<u16>,
    /// Start with the coordinator open.
    #[arg(long)]
    coordinator: bool,
    /// Start with this computer's local agents and incoming invitations.
    #[arg(long,conflicts_with_all=["coordinator","team"])]
    client: bool,
    /// Show a saved team in the coordinator. This never sends a message.
    #[arg(long)]
    team: Option<String>,
}

fn studio(
    opts: &Options,
    home: &std::path::Path,
) -> Result<(SocketAddr, Option<oneshot::Sender<()>>)> {
    if let Some(addr) = opts.connect {
        if !addr.ip().is_loopback() || addr.port() == 0 {
            bail!("Only a running Studio on this computer can be opened");
        }
        return Ok((addr, None));
    }
    if let Some(port) = opts.model_port {
        if std::env::var_os("ALLPAKA_LOCAL_API_KEY").is_some() {
            bail!("Set ALLPAKA_LOCAL_BASE_URL explicitly when using a local provider key");
        }
        // Before any threads or the OS event loop are started.
        std::env::set_var(
            "ALLPAKA_LOCAL_BASE_URL",
            format!("http://127.0.0.1:{port}/v1"),
        );
    }
    let workspace = if let Some(path) = &opts.workspace {
        path.clone()
    } else {
        let path = home.join("studio-workspace");
        std::fs::create_dir_all(&path)?;
        path
    };
    let settings = StudioOptions {
        bind: opts.bind,
        workspace,
        data_dir: opts.data_dir.clone(),
        ..Default::default()
    };
    let (tx, rx) = mpsc::channel();
    let (stop, closed) = oneshot::channel();
    std::thread::Builder::new()
        .name("studio-server".into())
        .spawn(move || {
            if let Err(err) = allpaka_chat::run_desktop(
                settings,
                DesktopWindow {
                    ready: tx.clone(),
                    closed,
                },
            ) {
                let _ = tx.send(Err(err));
            }
        })?;
    let addr = rx
        .recv_timeout(Duration::from_secs(45))
        .context("Studio startup timed out")??;
    Ok((addr, Some(stop)))
}

// WebKit uses the responder chain for editing. In a standalone app these
// menu items also provide Cmd+C, Cmd+V and the other native shortcuts.
#[cfg(target_os = "macos")]
fn menu() -> Result<muda::Menu> {
    use muda::{Menu, PredefinedMenuItem as Item, Submenu};
    let app = Submenu::with_items(
        "Allpaka Studio",
        true,
        &[
            &Item::hide(Some("Скрыть Allpaka Studio")),
            &Item::quit(Some("Завершить Allpaka Studio")),
        ],
    )?;
    let edit = Submenu::with_items(
        "Правка",
        true,
        &[
            &Item::undo(Some("Отменить")),
            &Item::redo(Some("Повторить")),
            &Item::separator(),
            &Item::cut(Some("Вырезать")),
            &Item::copy(Some("Скопировать")),
            &Item::paste(Some("Вставить")),
            &Item::select_all(Some("Выделить всё")),
        ],
    )?;
    let window = Submenu::with_items(
        "Окно",
        true,
        &[
            &Item::minimize(Some("Свернуть")),
            &Item::close_window(Some("Закрыть")),
        ],
    )?;
    let main = Menu::with_items(&[&app, &edit, &window])?;
    main.init_for_nsapp();
    Ok(main)
}

fn run() -> Result<()> {
    let opts = Options::parse();
    if opts
        .team
        .as_deref()
        .is_some_and(|id| !allpaka_chat::storage::valid_id(id))
    {
        bail!("Invalid team id");
    }
    let home = PathBuf::from(
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .context("Home directory unavailable")?,
    )
    .join(".allpaka");
    let (address, mut stop) = studio(&opts, &home)?;
    let origin = format!("http://{address}/");
    let mut url = origin.clone();
    if let Some(id) = opts.team {
        url.push_str("#team/");
        url.push_str(&id);
    } else if opts.client {
        url.push_str("#client");
    } else if opts.coordinator {
        url.push_str("#coordinator");
    }
    let loop_ = EventLoop::new();
    #[cfg(target_os = "macos")]
    let menu = menu()?;
    let window = WindowBuilder::new()
        .with_title("Allpaka Studio")
        .with_inner_size(LogicalSize::new(1350.0, 900.0))
        .with_min_inner_size(LogicalSize::new(520.0, 500.0))
        .build(&loop_)?;
    let mut context = WebContext::new(Some(home.join("studio-webview")));
    let webview = WebViewBuilder::new_with_web_context(&mut context)
        .with_url(&url)
        .with_navigation_handler(move |destination| destination.starts_with(&origin))
        .with_new_window_req_handler(|_, _| NewWindowResponse::Deny)
        .build(&window)?;
    window.set_focus();
    loop_.run(move |event, _, flow| {
        let _keep_alive = (&webview, &window, &context);
        #[cfg(target_os = "macos")]
        let _menu = &menu;
        *flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            if let Some(tx) = stop.take() {
                let _ = tx.send(());
            }
            *flow = ControlFlow::Exit;
        }
        // Every way out passes here, Quit in the menu included, and the
        // process ends without waiting for the server thread.
        if matches!(event, Event::LoopDestroyed) {
            allpaka_chat::flush_saves();
        }
    })
}

#[cfg(windows)]
fn report(message: &str) {
    #[link(name = "user32")]
    extern "system" {
        fn MessageBoxW(
            hwnd: *mut std::ffi::c_void,
            message: *const u16,
            title: *const u16,
            style: u32,
        ) -> i32;
    }
    let text = message.encode_utf16().chain(Some(0)).collect::<Vec<_>>();
    let title = "Allpaka Studio"
        .encode_utf16()
        .chain(Some(0))
        .collect::<Vec<_>>();
    // SAFETY: both UTF-16 arrays outlive the blocking OS dialog and end in NUL.
    unsafe {
        MessageBoxW(std::ptr::null_mut(), text.as_ptr(), title.as_ptr(), 0x10);
    }
}

fn main() {
    if let Err(err) = run() {
        #[cfg(windows)]
        report(&format!("{err:#}"));
        eprintln!("Allpaka Studio: {err:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn connect_opens_an_existing_studio_and_conflicts_with_a_new_one() {
        for extra in [
            vec!["--workspace", "/tmp"],
            vec!["--data-dir", "/tmp"],
            vec!["--bind", "127.0.0.1:0"],
            vec!["--model-port", "8099"],
        ] {
            let mut args = vec!["allpaka-studio", "--connect", "127.0.0.1:8100"];
            args.extend(extra.iter().copied());
            assert!(Options::try_parse_from(&args).is_err(), "{args:?}");
        }
        assert!(Options::try_parse_from([
            "allpaka-studio",
            "--connect",
            "127.0.0.1:8100",
            "--coordinator"
        ])
        .is_ok());
    }

    #[test]
    fn the_three_entry_points_and_the_port_are_validated() {
        assert!(Options::try_parse_from(["allpaka-studio", "--client"]).is_ok());
        assert!(Options::try_parse_from(["allpaka-studio", "--coordinator"]).is_ok());
        assert!(Options::try_parse_from(["allpaka-studio", "--team", "saved"]).is_ok());
        assert!(Options::try_parse_from(["allpaka-studio", "--client", "--coordinator"]).is_err());
        assert!(
            Options::try_parse_from(["allpaka-studio", "--client", "--team", "saved"]).is_err()
        );
        assert!(Options::try_parse_from(["allpaka-studio", "--model-port", "0"]).is_err());
    }
}
