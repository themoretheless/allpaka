//! One network transfer at a time. The window never waits for the next chunk:
//! a pause or cancel races the whole request, including DNS and response headers.
use crate::catalog::Model;
use crate::health::{self, Check, Server};
use crate::storage::Store;
use crate::transfer::{Hub, Progress};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread;
use tokio::sync::mpsc::{unbounded_channel, UnboundedReceiver, UnboundedSender};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Status {
    Available,
    Queued,
    Busy(Progress),
    Paused,
    Failed(String),
    Ready,
    Serving,
}

impl Status {
    pub fn in_queue(&self) -> bool {
        !matches!(self, Self::Available | Self::Ready | Self::Serving)
    }
}

pub enum Command {
    Start(Model),
    Pause(String),
    Cancel(Model),
    Lookup(String),
    Monitor(std::net::SocketAddr),
    Probe {
        id: String,
        key: String,
        path: std::path::PathBuf,
    },
    Stop,
}

pub enum Event {
    Status {
        id: String,
        status: Status,
        bytes: u64,
        free: Option<u64>,
    },
    Results(String, Result<Vec<Model>>),
    Resident(Server),
    Checked {
        id: String,
        key: String,
        result: Check,
    },
}

/// Stdio can stay idle for hours during a download. Coalesce progress and
/// server observations while preserving every terminal job transition.
#[derive(Default)]
struct Events {
    pending: Mutex<VecDeque<Event>>,
    #[cfg(test)]
    changed: std::sync::Condvar,
}
impl Events {
    fn send(&self, event: Event) {
        let mut events = self
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &event {
            Event::Resident(_) => events.retain(|e| !matches!(e, Event::Resident(_))),
            Event::Status { id, .. } => events.retain(|e| {
                !matches!(e, Event::Status { id: prev, status: Status::Busy(_), .. } if prev == id)
            }),
            _ => {}
        }
        events.push_back(event);
        #[cfg(test)]
        self.changed.notify_one();
    }
}

pub struct Queue {
    tx: UnboundedSender<Command>,
    events: Arc<Events>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Queue {
    pub fn new(store: impl Into<Arc<Store>>, hub: Hub) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let (tx, rx) = unbounded_channel();
        let events = Arc::<Events>::default();
        let worker = Worker {
            store: store.into(),
            hub,
            sink: events.clone(),
            waiting: VecDeque::new(),
            rx,
        };
        let handle = thread::Builder::new()
            .name("gguf-downloader".into())
            .spawn(move || runtime.block_on(worker.run()))?;
        Ok(Self {
            tx,
            events,
            handle: Some(handle),
        })
    }

    pub fn send(&self, cmd: Command) -> bool {
        self.tx.send(cmd).is_ok()
    }

    pub fn drain(&self) -> VecDeque<Event> {
        std::mem::take(
            &mut *self
                .events
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    #[cfg(test)]
    pub fn receive(&self, timeout: std::time::Duration) -> Option<Event> {
        let (mut pending, _) = self
            .events
            .changed
            .wait_timeout_while(
                self.events
                    .pending
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner),
                timeout,
                |events| events.is_empty(),
            )
            .unwrap();
        pending.pop_front()
    }

    pub fn stop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.send(Command::Stop);
            let _ = handle.join();
        }
    }
}

impl Drop for Queue {
    fn drop(&mut self) {
        self.stop();
    }
}

struct Worker {
    store: Arc<Store>,
    hub: Hub,
    sink: Arc<Events>,
    waiting: VecDeque<Model>,
    rx: UnboundedReceiver<Command>,
}

impl Worker {
    fn report(&self, model: &Model, status: Status) {
        let bytes = match &status {
            Status::Available => 0,
            Status::Ready => model.size(),
            _ => self.store.pending_bytes(model).unwrap_or_default(),
        };
        self.sink.send(Event::Status {
            id: model.id(),
            status,
            bytes,
            free: self.store.available(),
        });
    }

    fn receive(&mut self, command: Command, active: Option<&str>) {
        match command {
            Command::Start(model) => {
                let id = model.id();
                if active == Some(&id) || self.waiting.iter().any(|m| m.id() == id) {
                    return;
                }
                if self.store.published(&model) {
                    // A second click may have arrived just as the directory was published.
                    self.report(&model, Status::Ready);
                } else if let Err(e) = self.store.prepare(&model) {
                    self.report(&model, Status::Failed(e.to_string()));
                } else {
                    self.report(&model, Status::Queued);
                    self.waiting.push_back(model);
                }
            }
            Command::Pause(id) => {
                if let Some(pos) = self.waiting.iter().position(|m| m.id() == id) {
                    let model = self.waiting.remove(pos).unwrap();
                    self.report(&model, Status::Paused);
                }
            }
            Command::Cancel(model) => {
                self.waiting.retain(|m| m.id() != model.id());
                let status = match self.store.discard(&model) {
                    Ok(()) => Status::Available,
                    Err(_) if self.store.published(&model) => Status::Ready,
                    Err(e) => Status::Failed(e.to_string()),
                };
                self.report(&model, status);
            }
            Command::Lookup(repo) => {
                let hub = self.hub.clone();
                let sink = self.sink.clone();
                tokio::spawn(async move {
                    let result = hub.lookup(&repo).await;
                    sink.send(Event::Results(repo, result));
                });
            }
            Command::Monitor(addr) => {
                let sink = self.sink.clone();
                tokio::spawn(async move {
                    let Ok(client) = health::client() else { return };
                    let mut state = Server::Unknown;
                    loop {
                        let next = health::resident(&client, addr).await;
                        if next != state {
                            state = next;
                            sink.send(Event::Resident(state.clone()));
                        }
                        tokio::time::sleep(std::time::Duration::from_secs(4)).await;
                    }
                });
            }
            Command::Probe { id, key, path } => {
                let sink = self.sink.clone();
                tokio::spawn(async move {
                    let result = health::probe(&path, &key).await;
                    sink.send(Event::Checked { id, key, result });
                });
            }
            Command::Stop => unreachable!(),
        }
    }

    async fn run(mut self) {
        loop {
            let Some(model) = self.waiting.pop_front() else {
                match self.rx.recv().await {
                    Some(Command::Stop) | None => return,
                    Some(command) => self.receive(command, None),
                }
                continue;
            };
            let id = model.id();
            // Network setup and hashing are cancellable. Finish dropping the
            // writer before counting a paused prefix or discarding a file.
            let hub = self.hub.clone();
            let store = self.store.clone();
            let sink = self.sink.clone();
            let mut transfer = Box::pin(hub.download(&store, &model, |progress| {
                sink.send(Event::Status {
                    id: id.clone(),
                    status: Status::Busy(progress),
                    bytes: progress.bytes,
                    free: None,
                });
            }));
            let interrupted = loop {
                tokio::select! {
                    biased;
                    control=self.rx.recv()=> match control {
                        Some(Command::Stop)|None=>return,
                        Some(Command::Pause(key)) if key==id=>break Some(false),
                        Some(Command::Cancel(cancel)) if cancel.id()==id=>break Some(true),
                        Some(command)=>self.receive(command,Some(&id)),
                    },
                    result=&mut transfer=>{
                        match result {
                            Ok(())=>self.report(&model,Status::Ready),
                            Err(e)=>self.report(&model,Status::Failed(e.to_string())),
                        }
                        break None
                    }
                }
            };
            drop(transfer);
            match interrupted {
                Some(true) => self.receive(Command::Cancel(model), None),
                Some(false) => self.report(&model, Status::Paused),
                None => (),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transfer::Phase;
    #[test]
    fn idle_clients_receive_latest_bytes_and_final_transitions() {
        let events = Events::default();
        let transfer = |bytes, status| Event::Status {
            id: "a".to_string(),
            bytes,
            free: None,
            status,
        };
        events.send(transfer(0, Status::Queued));
        for bytes in 1..=3000 {
            events.send(transfer(
                bytes,
                Status::Busy(Progress {
                    phase: Phase::Downloading,
                    bytes,
                    rate: 500,
                    part: 1,
                }),
            ));
            events.send(Event::Resident(if bytes % 2 == 0 {
                Server::Offline
            } else {
                Server::Unknown
            }));
        }
        {
            let items = events
                .pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            assert_eq!(items.len(), 3);
            assert!(matches!(&items[1], Event::Status { bytes: 3000, .. }));
            assert!(matches!(&items[2], Event::Resident(Server::Offline)));
        }
        events.send(transfer(3000, Status::Paused));
        let items = events
            .pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(items.len(), 3);
        assert!(matches!(
            &items[0],
            Event::Status {
                status: Status::Queued,
                ..
            }
        ));
        assert!(matches!(
            &items[2],
            Event::Status {
                status: Status::Paused,
                ..
            }
        ));
    }
}
