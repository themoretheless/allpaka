//! Keep local control IPC and disk work off the window thread.
use crate::{
    control::Client,
    library::{Action, Snapshot},
};
use anyhow::Result;
use std::{sync::mpsc, thread, time::Duration};

pub(super) struct Bridge {
    tx: Option<mpsc::Sender<Action>>,
    pub events: mpsc::Receiver<Result<Snapshot>>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Bridge {
    pub fn new(mut client: Client, wake: impl Fn() + Send + 'static) -> Result<(Self, Snapshot)> {
        let snapshot = client.request(Action::Snapshot)?;
        let mut version = snapshot.version;
        let (tx, rx) = mpsc::channel();
        let (changes, events) = mpsc::channel();
        let handle = thread::Builder::new()
            .name("model-window".into())
            .spawn(move || {
                let mut delay = Duration::from_millis(350);
                loop {
                    let action = match rx.recv_timeout(delay) {
                        Ok(command) => command,
                        Err(mpsc::RecvTimeoutError::Timeout) => Action::Snapshot,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    };
                    let event = match client.poll(action, Some(version)) {
                        Ok(None) => continue,
                        Ok(Some(s)) => {
                            delay = if s.entries.iter().any(|e| e.status.in_queue()) {
                                Duration::from_millis(120)
                            } else {
                                Duration::from_millis(350)
                            };
                            version = s.version;
                            Ok(s)
                        }
                        Err(e) => {
                            delay = Duration::from_secs(2);
                            Err(e)
                        }
                    };
                    if changes.send(event).is_err() {
                        break;
                    }
                    wake();
                }
            })?;
        Ok((
            Self {
                tx: Some(tx),
                events,
                handle: Some(handle),
            },
            snapshot,
        ))
    }
    pub fn send(&self, action: Action) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.send(action).is_ok())
    }
}
impl Drop for Bridge {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
