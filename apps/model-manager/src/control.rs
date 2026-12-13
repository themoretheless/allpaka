//! The window and stdio clients share one queue for the same library. Only the
//! lock holder listens. The loopback port is ephemeral, metadata is private,
//! and commands can only refer to known IDs in the owner's inventory.
use crate::{
    library::{Action, Library, Snapshot},
    sources::Indexes,
    storage::{self, Store},
};
use allpaka_model_hub::Options;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    fs::TryLockError,
    io::{Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

const CONTACT: &str = "control.json";
const LIMIT: u64 = 32 * 1024 * 1024;
type Shared = Arc<Mutex<Library>>;
type Response = std::result::Result<Option<Snapshot>, String>;

#[derive(Clone, Serialize, Deserialize)]
struct Contact {
    port: u16,
    secret: [u8; 32],
    #[serde(default)]
    indexes: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    libraries: Vec<std::path::PathBuf>,
}
impl Contact {
    fn compatible(&self, options: &Options, snapshot: &Snapshot) -> Result<()> {
        let indexes = Indexes::parse(&options.repository)?.keys()?;
        ensure!(
            indexes.iter().all(|(name, key)| self.indexes.get(name) == Some(key)),
            "Уже открыт менеджер с другими HTTPS-каталогами. Перезапустите его с нужными --repository"
        );
        ensure!(
            options.library.iter().all(|path| self
                .libraries
                .contains(&path.canonicalize().unwrap_or_else(|_| path.clone()))),
            "Уже открыт менеджер с другим набором папок. Перезапустите его с нужными --library"
        );
        ensure!(
            options.server == SocketAddr::from((Ipv4Addr::LOCALHOST, 8099))
                || snapshot.address == Some(options.server),
            "Менеджер уже подключён к другому серверу. Перезапустите его с нужным --server"
        );
        Ok(())
    }

    fn addr(&self) -> SocketAddr {
        (Ipv4Addr::LOCALHOST, self.port).into()
    }
    fn exchange(&self, action: Action, since: Option<u64>) -> Result<Option<Snapshot>> {
        let mut stream = TcpStream::connect_timeout(&self.addr(), Duration::from_secs(2))?;
        stream.set_read_timeout(Some(Duration::from_secs(10)))?;
        stream.set_write_timeout(Some(Duration::from_secs(2)))?;
        let mut request = self.secret.to_vec();
        serde_json::to_writer(&mut request, &(action, since))?;
        ensure!(request.len() <= 8192, "Слишком длинная команда");
        stream.write_all(&request)?;
        stream.shutdown(std::net::Shutdown::Write)?;
        let data: Response = serde_json::from_reader(std::io::BufReader::new(stream.take(LIMIT)))?;
        data.map_err(anyhow::Error::msg)
    }
}
struct Host {
    stop: Arc<AtomicBool>,
    addr: SocketAddr,
    join: Option<thread::JoinHandle<()>>,
}
impl Drop for Host {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(500));
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}
fn handle(mut stream: TcpStream, library: &Shared, contact: &Contact) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(4)))?;
    let mut key = [0u8; 32];
    stream.read_exact(&mut key)?;
    ensure!(key == contact.secret, "Неверный ключ клиента");
    let (action, since): (Action, Option<u64>) =
        serde_json::from_reader(std::io::BufReader::new((&mut stream).take(8192)))?;
    let reply: Response = library
        .lock()
        .map_err(|_| anyhow::anyhow!("Ошибка очереди"))?
        .exchange(action, since)
        .map_err(|e| e.to_string());
    let mut out = std::io::BufWriter::new(stream);
    serde_json::to_writer(&mut out, &reply)?;
    out.flush()?;
    Ok(())
}
impl Host {
    fn serve(library: Shared, options: Option<&Options>) -> Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let addr = listener.local_addr()?;
        let mut secret = [0u8; 32];
        getrandom::fill(&mut secret)
            .map_err(|_| anyhow::anyhow!("Не удалось создать ключ клиента"))?;
        let contact = Contact {
            port: addr.port(),
            secret,
            indexes: match options {
                Some(opts) => Indexes::parse(&opts.repository)?.keys()?,
                None => Default::default(),
            },
            libraries: options
                .map(Options::libraries)
                .unwrap_or_default()
                .into_iter()
                .map(|path| path.canonicalize().unwrap_or(path))
                .collect(),
        };
        library
            .lock()
            .map_err(|_| anyhow::anyhow!("Ошибка очереди"))?
            .store
            .record(CONTACT, &contact)?;
        let stop = Arc::new(AtomicBool::new(false));
        let closing = stop.clone();
        let join = thread::Builder::new()
            .name("model-controls".into())
            .spawn(move || {
                for stream in listener.incoming() {
                    if closing.load(Ordering::Acquire) {
                        break;
                    }
                    if let Ok(s) = stream {
                        let _ = handle(s, &library, &contact);
                    }
                }
                if let Ok(library) = library.lock() {
                    let _ = library.store.clear_contact();
                }
            })?;
        Ok(Self {
            stop,
            addr,
            join: Some(join),
        })
    }
}

enum Connection {
    Local {
        library: Shared,
        _host: Option<Host>,
    },
    Peer(Contact),
}

pub struct Client {
    connection: Connection,
    options: Option<Options>,
}
impl Client {
    #[cfg(test)]
    pub fn serving(library: Library) -> Result<Self> {
        let library = Arc::new(Mutex::new(library));
        let host = Host::serve(library.clone(), None)?;
        Ok(Self {
            connection: Connection::Local {
                library,
                _host: Some(host),
            },
            options: None,
        })
    }

    pub fn is_peer(&self) -> bool {
        matches!(self.connection, Connection::Peer(_))
    }

    #[cfg(test)]
    pub fn private(library: Library) -> Self {
        Self {
            connection: Connection::Local {
                library: Arc::new(Mutex::new(library)),
                _host: None,
            },
            options: None,
        }
    }
    pub fn open(options: &Options) -> Result<Self> {
        let root = options.root().context("Укажите --directory")?;
        let connection = match Store::open(&root) {
            Ok(store) => {
                store.clear_contact()?;
                let library = Arc::new(Mutex::new(Library::open(store, options)?));
                let host = if options.check || options.call.is_some() || options.execute.is_some() {
                    None
                } else {
                    Some(Host::serve(library.clone(), Some(options))?)
                };
                Connection::Local {
                    library,
                    _host: host,
                }
            }
            Err(e)
                if matches!(
                    e.downcast_ref::<TryLockError>(),
                    Some(TryLockError::WouldBlock)
                ) =>
            {
                for _ in 0..30 {
                    if let Ok(contact) = storage::metadata::<Contact>(&root, CONTACT) {
                        if let Ok(Some(snapshot)) = contact.exchange(Action::Snapshot, None) {
                            ensure!(
                                snapshot.root == root.canonicalize()?,
                                "Другой каталог у активного окна"
                            );
                            contact.compatible(options, &snapshot)?;
                            return Ok(Self {
                                connection: Connection::Peer(contact),
                                options: Some(options.clone()),
                            });
                        }
                    }
                    thread::sleep(Duration::from_millis(50));
                }
                bail!("Папка занята, менеджер не отвечает");
            }
            Err(e) => return Err(e),
        };
        Ok(Self {
            connection,
            options: Some(options.clone()),
        })
    }
    pub fn poll(&mut self, action: Action, since: Option<u64>) -> Result<Option<Snapshot>> {
        match &self.connection {
            Connection::Local { library, .. } => library
                .lock()
                .map_err(|_| anyhow::anyhow!("Ошибка очереди"))?
                .exchange(action, since),
            Connection::Peer(peer) => {
                let read = matches!(action, Action::Snapshot);
                let result = peer.exchange(action, since);
                if read && result.is_err() {
                    // Only retry reads when the other window has just closed.
                    let options = self.options.as_ref().context("Менеджер отключился")?;
                    *self = Self::open(options)?;
                    return self.poll(Action::Snapshot, None);
                }
                result
            }
        }
    }
    pub fn request(&mut self, action: Action) -> Result<Snapshot> {
        self.poll(action, None)?.context("Нет состояния библиотеки")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[test]
    fn a_peer_cannot_silently_rebind_an_index_or_server() {
        let root = tempfile::tempdir().unwrap();
        let mut args = crate::Args::try_parse_from([
            "allpaka-model-manager",
            "--mcp",
            "--directory",
            root.path().to_str().unwrap(),
            "--repository",
            "lab=https://index.example/models.json",
            "--server",
            "127.0.0.1:12345",
        ])
        .unwrap()
        .options;
        let host = Client::open(&args).unwrap();
        assert!(!host.is_peer());
        assert!(Client::open(&args).unwrap().is_peer());
        args.server.set_port(12346);
        assert!(Client::open(&args).is_err());
        args.server.set_port(12345);
        args.repository = vec!["lab=https://other.example/models.json".into()];
        assert!(Client::open(&args).is_err());
        args.repository.clear();
        args.library.push(root.path().join("secondary"));
        assert!(Client::open(&args).is_err());
        args.library.clear();
        assert!(Client::open(&args).unwrap().is_peer());
        drop(host);
        assert!(storage::metadata::<Contact>(root.path(), CONTACT).is_err());
    }
}
