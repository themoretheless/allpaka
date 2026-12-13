//! One state machine for the native window, MCP, and one-shot JSON commands.
//! Controls crossing the local bridge carry IDs, never paths or model manifests.
use crate::{
    catalog::{self, Model, Provider},
    health::{self, Check, Server},
    queue::{Command, Event, Queue, Status},
    sources::{Indexes, Query},
    storage::{self, Store},
    transfer::Hub,
};
use allpaka_model_hub::{discovery, local_file_key, Options};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashSet},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub id: String,
    pub model: Model,
    pub status: Status,
    pub bytes: u64,
    pub order: u64,
    pub file_key: Option<String>,
    pub check: Check,
}
impl Entry {
    pub fn new(model: Model) -> Self {
        Self {
            id: model.id(),
            model,
            status: Status::Available,
            bytes: 0,
            order: 0,
            file_key: None,
            check: Check::Unknown,
        }
    }
    pub fn ready(&self) -> bool {
        matches!(self.status, Status::Ready)
    }
    pub fn path(&self, root: &Path) -> Option<PathBuf> {
        self.ready().then(|| self.model.path(root)).flatten()
    }
    fn published(&mut self, root: &Path, engine: Option<&str>) {
        self.status = Status::Ready;
        self.bytes = self.model.size();
        let key = self
            .model
            .path(root)
            .and_then(|path| local_file_key(&path).ok());
        if key != self.file_key {
            self.check = key
                .as_deref()
                .zip(engine)
                .and_then(|(file, engine)| {
                    let record: Record =
                        storage::metadata(root, &format!("check-{file}.json")).ok()?;
                    (record.engine == engine && record.check.finished()).then_some(record.check)
                })
                .unwrap_or_default();
            self.file_key = key;
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Record {
    engine: String,
    check: Check,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Lookup {
    Pending,
    Found(Vec<String>),
    Error(String),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Snapshot {
    pub version: u64,
    pub root: PathBuf,
    pub entries: Vec<Entry>,
    pub free: Option<u64>,
    pub skipped: usize,
    pub indexes: Vec<String>,
    pub server: Server,
    pub address: Option<SocketAddr>,
    pub lookups: BTreeMap<String, Lookup>,
}
impl Snapshot {
    /// Unmatched server names are read-only. Keep them out of the mutable
    /// queue, never infer a local path or manufacture a downloadable model.
    fn with_running(mut self) -> Self {
        if let Server::Online { models } = &self.server {
            let local: HashSet<_> = self
                .entries
                .iter()
                .filter_map(|e| e.file_key.clone())
                .collect();
            for (key, name) in models {
                if local.contains(key) {
                    continue;
                }
                let mut entry = Entry::new(Model {
                    title: name.clone(),
                    provider: Provider::Server { key: key.clone() },
                    files: vec![],
                    repository: String::new(),
                    revision: String::new(),
                });
                entry.status = Status::Serving;
                entry.file_key = Some(key.clone());
                self.entries.push(entry);
            }
        }
        self
    }
    pub fn entry(&self, id: &str) -> Result<&Entry> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .context("Модель отсутствует в каталоге")
    }
    pub fn live(&self, entry: &Entry) -> Option<bool> {
        self.server.running(entry.file_key.as_deref())
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Snapshot,
    Lookup(String),
    Start(String),
    Pause(String),
    Resume(String),
    Cancel(String),
    Probe(String),
    Refresh,
}

pub struct Library {
    pub store: Arc<Store>,
    queue: Queue,
    snap: Snapshot,
    roots: Vec<PathBuf>,
    cached: Vec<Model>,
    engine: Option<String>,
    order: u64,
}

impl Drop for Library {
    fn drop(&mut self) {
        self.queue.stop();
        // An idle MCP client may close without polling a finished probe.
        self.update();
    }
}

impl Library {
    pub fn open(store: Store, options: &Options) -> Result<Self> {
        let mut hub = Hub::new()?;
        hub.indexes = Indexes::parse(&options.repository)?;
        Self::new(
            store,
            hub,
            catalog::bundled()?,
            options.libraries(),
            (!options.check).then_some(options.server),
        )
    }

    pub fn new(
        store: Store,
        hub: Hub,
        mut models: Vec<Model>,
        mut roots: Vec<PathBuf>,
        address: Option<SocketAddr>,
    ) -> Result<Self> {
        let root = store.root().to_owned();
        let store = Arc::new(store);
        let mut known: HashSet<_> = models.iter().map(Model::id).collect();
        let mut cached: Vec<Model> = storage::metadata(&root, "resolved.json").unwrap_or_default();
        cached.retain(|m| m.validate().is_ok() && known.insert(m.id()));
        models.extend(cached.iter().cloned());
        roots.insert(0, root.clone());
        let mut seed = [0u8; 8];
        getrandom::fill(&mut seed).map_err(|_| anyhow::anyhow!("Нет источника случайных чисел"))?;
        let snap = Snapshot {
            version: u64::from_le_bytes(seed),
            root,
            entries: models.into_iter().map(Entry::new).collect(),
            free: store.available(),
            skipped: 0,
            indexes: hub.indexes.names(),
            server: Server::Unknown,
            address,
            lookups: BTreeMap::new(),
        };
        let queue = Queue::new(store.clone(), hub)?;
        let engine = health::engine().ok().and_then(|p| local_file_key(&p).ok());
        let mut library = Self {
            store,
            queue,
            snap,
            roots,
            cached,
            engine,
            order: 0,
        };
        library.rescan()?;
        if let Some(addr) = address {
            library.send(Command::Monitor(addr))?;
        }
        Ok(library)
    }

    fn rescan(&mut self) -> Result<()> {
        let (saved, mut skipped) = self.store.scan()?;
        let mut published = HashSet::new();
        let root = &self.snap.root;
        let entries = &mut self.snap.entries;
        for job in saved {
            let id = job.model.id();
            let entry = match entries.iter_mut().find(|e| e.id == id) {
                Some(e) => e,
                None => {
                    entries.push(Entry::new(job.model));
                    entries.last_mut().unwrap()
                }
            };
            if job.published {
                entry.published(root, self.engine.as_deref());
                published.insert(id);
            } else if matches!(entry.status, Status::Available | Status::Ready) {
                entry.bytes = job.bytes;
                entry.status = Status::Paused;
                entry.file_key = None;
                entry.check = Check::Unknown;
            }
        }
        let inventory = discovery::scan(&self.roots, Some(root));
        skipped += inventory.skipped;
        entries.retain(|e| match &e.model.provider {
            Provider::Local { key, .. } => inventory.models.contains_key(key),
            _ => true,
        });
        let mut keys = HashSet::new();
        for e in entries.iter_mut() {
            if e.ready()
                && !published.contains(&e.id)
                && !matches!(e.model.provider, Provider::Local { .. })
            {
                e.status = Status::Available;
                e.bytes = 0;
                e.file_key = None;
                e.check = Check::Unknown;
            }
            if let Some(key) = e.file_key.as_ref() {
                keys.insert(key.clone());
            }
        }
        for (key, file) in inventory.models {
            if keys.insert(key) {
                let mut entry = Entry::new(Model::local(file));
                entry.published(root, self.engine.as_deref());
                entries.push(entry);
            }
        }
        self.snap.skipped = skipped;
        self.snap.free = self.store.available();
        Ok(())
    }

    fn send(&self, command: Command) -> Result<()> {
        ensure!(self.queue.send(command), "Очередь недоступна");
        Ok(())
    }

    fn update(&mut self) {
        for event in self.queue.drain() {
            self.snap.version = self.snap.version.wrapping_add(1);
            let entries = &mut self.snap.entries;
            match event {
                Event::Status {
                    id,
                    status,
                    bytes,
                    free,
                } => {
                    if free.is_some() {
                        self.snap.free = free;
                    }
                    if let Some(e) = entries.iter_mut().find(|e| e.id == id) {
                        if matches!(status, Status::Ready) {
                            e.published(&self.snap.root, self.engine.as_deref());
                        } else {
                            e.bytes = bytes;
                            e.status = status;
                        }
                    }
                }
                Event::Resident(server) => self.snap.server = server,
                Event::Checked { id, key, result } => {
                    if let Some(e) = entries
                        .iter_mut()
                        .find(|e| e.id == id && e.file_key.as_ref() == Some(&key))
                    {
                        e.check = result.clone();
                        if let Some(engine) = self.engine.clone() {
                            let _ = self.store.record(
                                &format!("check-{key}.json"),
                                &Record {
                                    engine,
                                    check: result,
                                },
                            );
                        }
                    }
                }
                Event::Results(repo, result) => {
                    let query = match result {
                        Ok(models) => {
                            let mut known: HashSet<_> =
                                entries.iter().map(|e| e.id.clone()).collect();
                            let mut ids = Vec::new();
                            for model in models {
                                let id = model.id();
                                if known.insert(id.clone()) {
                                    self.cached.push(model.clone());
                                    entries.push(Entry::new(model));
                                }
                                ids.push(id);
                            }
                            // Remember recent choices across separate one-shot CLI calls.
                            // Pending and finished jobs always have their own manifests.
                            let mut size = 2;
                            let keep = self
                                .cached
                                .iter()
                                .rev()
                                .take_while(|m| {
                                    size += serde_json::to_vec(m)
                                        .map_or(usize::MAX / 2, |b| b.len() + 1);
                                    size < 512 * 1024
                                })
                                .count();
                            self.cached.drain(..self.cached.len() - keep);
                            let _ = self.store.record("resolved.json", &self.cached);
                            Lookup::Found(ids)
                        }
                        Err(e) => Lookup::Error(e.to_string()),
                    };
                    self.snap.lookups.insert(repo, query);
                }
            }
        }
    }

    fn command(&mut self, action: Action) -> Result<()> {
        match action {
            Action::Snapshot => return Ok(()),
            Action::Refresh => self.rescan()?,
            Action::Lookup(input) => {
                let query = Query::parse(&input, "hf").context("Неверный адрес репозитория")?;
                if let Query::Index(name) = &query {
                    ensure!(
                        self.snap.indexes.contains(name),
                        "Нет такого HTTPS-каталога"
                    );
                }
                let repo = query.canonical();
                if !matches!(self.snap.lookups.get(&repo), Some(Lookup::Pending)) {
                    ensure!(
                        self.snap
                            .lookups
                            .values()
                            .filter(|l| matches!(l, Lookup::Pending))
                            .count()
                            < 4,
                        "Подождите, пока откроются другие репозитории"
                    );
                    self.send(Command::Lookup(repo.clone()))?;
                    self.snap.lookups.insert(repo, Lookup::Pending);
                }
            }
            Action::Start(ref id) | Action::Resume(ref id) => {
                let entry = self.snap.entry(id)?;
                if matches!(action, Action::Resume(_)) {
                    ensure!(
                        matches!(entry.status, Status::Paused | Status::Failed(_)),
                        "Модель не на паузе"
                    );
                } else if matches!(
                    entry.status,
                    Status::Queued | Status::Busy(_) | Status::Ready
                ) {
                    return Ok(());
                }
                self.send(Command::Start(entry.model.clone()))?;
                self.order += 1;
                if let Some(e) = self.snap.entries.iter_mut().find(|e| &e.id == id) {
                    e.order = self.order;
                    e.status = Status::Queued;
                }
            }
            Action::Pause(id) => {
                ensure!(
                    matches!(
                        self.snap.entry(&id)?.status,
                        Status::Queued | Status::Busy(_) | Status::Paused
                    ),
                    "Нет активной загрузки"
                );
                self.send(Command::Pause(id))?;
            }
            Action::Cancel(id) => {
                let entry = self.snap.entry(&id)?;
                ensure!(
                    entry.status.in_queue(),
                    "Можно отменить только незавершённую загрузку"
                );
                self.send(Command::Cancel(entry.model.clone()))?;
            }
            Action::Probe(id) => {
                if self
                    .snap
                    .entries
                    .iter()
                    .any(|e| matches!(e.check, Check::Checking))
                {
                    bail!("Дождитесь завершения проверки");
                }
                let entry = self.snap.entry(&id)?;
                let path = entry.path(&self.snap.root).context("Модель не загружена")?;
                let key = entry.file_key.clone().context("Обновите список моделей")?;
                self.send(Command::Probe {
                    id: id.clone(),
                    key,
                    path,
                })?;
                self.snap
                    .entries
                    .iter_mut()
                    .find(|e| e.id == id)
                    .unwrap()
                    .check = Check::Checking;
            }
        }
        self.snap.version = self.snap.version.wrapping_add(1);
        Ok(())
    }

    pub fn exchange(&mut self, action: Action, since: Option<u64>) -> Result<Option<Snapshot>> {
        self.update();
        self.command(action)?;
        Ok((Some(self.snap.version) != since).then(|| self.snap.clone().with_running()))
    }
}
