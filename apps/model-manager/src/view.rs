//! Presentation and commands for the Forma form. Only the UI thread owns properties.
mod bridge;
use crate::catalog::{Model, Provider};
use crate::control::Client;
use crate::health::{Check, Server};
use crate::library::{Action, Entry, Lookup};
use crate::queue::Status;
use crate::sources::{self, Query};
use crate::transfer::Phase;
#[cfg(test)]
use crate::{catalog, library::Library, storage::Store, transfer::Hub};
use anyhow::{Context, Result};
use bridge::Bridge;
use forma::binding::Property;
use std::collections::HashSet;
use std::{
    cell::{Cell, RefCell},
    path::{Path, PathBuf},
    rc::Rc,
};
const PAGE_SIZE: usize = 64;

#[derive(Clone, PartialEq, Debug)]
struct Item {
    id: String,
    title: String,
    accessible: String,
    detail: String,
    size: String,
    selected: bool,
}

impl Entry {
    fn size_label(&self) -> String {
        if matches!(self.status, Status::Serving) {
            "Сервер".into()
        } else {
            size(self.model.size())
        }
    }
    fn subtitle(&self, server: &Server) -> String {
        let state = match &self.status {
            Status::Available => self
                .model
                .repository
                .split('/')
                .next()
                .unwrap_or("HF")
                .to_string(),
            Status::Queued => "В очереди".to_owned(),
            Status::Serving => "Работает · вне библиотеки".to_owned(),
            Status::Ready => match (server.running(self.file_key.as_deref()), &self.check) {
                (Some(true), _) => "Работает".into(),
                (_, Check::Unknown) => "На диске".into(),
                (_, check) => format!("На диске · {}", check.label()),
            },
            Status::Paused => "Приостановлено".to_owned(),
            Status::Failed(_) => "Ошибка".to_owned(),
            Status::Busy(p) => format!(
                "{} {}%",
                phase(p.phase),
                percent(p.bytes, self.model.size())
            ),
        };
        format!("{}  ·  {state}", self.model.quant())
    }
}

fn phase(p: Phase) -> &'static str {
    match p {
        Phase::Connecting => "Подключение",
        Phase::Downloading => "Загрузка",
        Phase::Verifying => "Проверка SHA-256",
    }
}

fn percent(n: u64, total: u64) -> u64 {
    n.saturating_mul(100)
        .checked_div(total)
        .unwrap_or_default()
        .min(100)
}

fn size(bytes: u64) -> String {
    let text = match bytes {
        0..1024 => format!("{bytes} Б"),
        1024..1048576 => format!("{:.0} КиБ", bytes as f64 / 1024.),
        1048576..1073741824 => format!("{:.0} МиБ", bytes as f64 / 1048576.),
        _ => format!("{:.2} ГиБ", bytes as f64 / 1073741824.),
    };
    text.replace('.', ",")
}

fn short(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.into();
    }
    let keep = (limit.saturating_sub(1)) / 2;
    let tail = text.chars().rev().take(keep).collect::<Vec<_>>();
    format!(
        "{}…{}",
        text.chars().take(limit - keep - 1).collect::<String>(),
        tail.iter().rev().collect::<String>()
    )
}

fn label(text: &str, count: usize) -> String {
    if count == 0 {
        text.into()
    } else {
        format!("{text}  {count}")
    }
}

fn seconds(t: u64) -> String {
    match t {
        0..60 => format!("{} с", t.max(1)),
        60..3600 => format!("{} мин", t / 60),
        _ => format!("{} ч {} мин", t / 3600, t % 3600 / 60),
    }
}

pub struct DownloadsVm {
    entries: RefCell<Vec<Entry>>,
    queue: Bridge,
    server: RefCell<Server>,
    address: Cell<Option<std::net::SocketAddr>>,
    indexes: RefCell<Vec<String>>,
    waiting: RefCell<Option<String>>,
    results: RefCell<Option<HashSet<String>>>,
    root: PathBuf,
    current: RefCell<String>,
    page: Cell<usize>,
    provider: Property<String>,
    running_title: Property<String>,
    search_hint: Property<String>,
    probe_text: Property<String>,
    checking: Property<bool>,
    show_origin: Property<bool>,
    origin_text: Property<String>,
    confirm: RefCell<Option<String>>,
    available: Cell<Option<u64>>,
    needs_space: Cell<bool>,
    message: RefCell<String>,
    #[cfg(feature = "native")]
    clipboard: RefCell<Option<arboard::Clipboard>>,
    pub window_width: Property<i32>,
    pub window_height: Property<i32>,
    light: Property<bool>,
    tab: Property<String>,
    query: Property<String>,
    queue_title: Property<String>,
    library_title: Property<String>,
    heading: Property<String>,
    empty: Property<String>,
    items: Property<Vec<Item>>,
    storage: Property<String>,
    free: Property<String>,
    show_repo: Property<bool>,
    several_indexes: Property<bool>,
    repo_busy: Property<bool>,
    repo_text: Property<String>,
    more: Property<bool>,
    previous: Property<bool>,
    selected: Property<bool>,
    expanded: Property<bool>,
    transfer: Property<bool>,
    progress: Property<i32>,
    note: Property<String>,
    subnote: Property<String>,
    can_cancel: Property<bool>,
    ready: Property<bool>,
    cancel_text: Property<String>,
    hash: Property<String>,
    revision: Property<String>,
    stats: Property<String>,
    idle_text: Property<String>,
    idle_action: Property<String>,
    title: Property<String>,
    source: Property<String>,
    quant: Property<String>,
    status: Property<String>,
    action: Property<String>,
}

impl DownloadsVm {
    #[cfg(test)]
    pub fn open(path: &Path, wake: impl Fn() + Send + Sync + 'static) -> Result<Rc<Self>> {
        Self::new(Store::open(path)?, Hub::new()?, catalog::bundled()?, wake)
    }
    #[cfg(test)]
    fn new(
        store: Store,
        hub: Hub,
        models: Vec<Model>,
        wake: impl Fn() + Send + Sync + 'static,
    ) -> Result<Rc<Self>> {
        let library = Library::new(store, hub, models, vec![], None)?;
        Self::connect(Client::private(library), wake)
    }
    pub fn connect(client: Client, wake: impl Fn() + Send + Sync + 'static) -> Result<Rc<Self>> {
        let (queue, snapshot) = Bridge::new(client, wake)?;
        let entries = snapshot.entries;
        let root = snapshot.root;
        let free = snapshot.free;
        let invalid = snapshot.skipped;
        let text = || Property::new(String::new());
        let vm = Rc::new(Self {
            entries: RefCell::new(entries),
            queue,
            root,
            current: RefCell::default(),
            page: Cell::new(0),
            server: RefCell::new(snapshot.server),
            address: Cell::new(snapshot.address),
            indexes: RefCell::new(snapshot.indexes),
            waiting: RefCell::default(),
            results: RefCell::default(),
            provider: Property::new("hf".into()),
            running_title: text(),
            search_hint: text(),
            probe_text: text(),
            checking: Property::new(false),
            show_origin: Property::new(false),
            origin_text: text(),
            confirm: RefCell::default(),
            available: Cell::new(None),
            needs_space: Cell::new(false),
            message: RefCell::default(),
            #[cfg(feature = "native")]
            clipboard: RefCell::default(),
            window_width: Property::new(992),
            window_height: Property::new(688),
            light: Property::new(false),
            tab: Property::new("catalog".into()),
            query: text(),
            queue_title: text(),
            library_title: text(),
            heading: text(),
            empty: text(),
            items: Property::new(Vec::new()),
            storage: text(),
            free: text(),
            show_repo: Property::new(false),
            several_indexes: Property::new(false),
            repo_busy: Property::new(false),
            repo_text: text(),
            more: Property::new(false),
            previous: Property::new(false),
            selected: Property::new(false),
            expanded: Property::new(true),
            transfer: Property::new(false),
            progress: Property::new(1),
            note: text(),
            subnote: text(),
            can_cancel: Property::new(false),
            ready: Property::new(false),
            cancel_text: text(),
            hash: text(),
            revision: text(),
            stats: text(),
            idle_text: text(),
            idle_action: text(),
            title: text(),
            source: text(),
            quant: text(),
            status: text(),
            action: text(),
        });
        if invalid != 0 {
            vm.message
                .replace(format!("Пропущено повреждённых папок — {invalid}"));
        }
        vm.set_free(free);
        vm.refresh();
        Ok(vm)
    }

    fn set_free(&self, n: Option<u64>) {
        if let Some(bytes) = n {
            self.available.set(Some(bytes));
            self.free.set(format!("Свободно {}", size(bytes)));
        }
    }

    fn selected_model(&self) -> Option<Model> {
        self.entries
            .borrow()
            .iter()
            .find(|e| e.id == *self.current.borrow())
            .map(|e| e.model.clone())
    }

    pub fn resize(&self, width: i32, height: i32) {
        self.window_width.set(width.max(800));
        self.window_height.set(height.max(540));
        self.expanded.set(height >= 628);
        self.refresh();
    }
    pub fn poll(&self) {
        let mut changed = false;
        for event in self.queue.events.try_iter() {
            changed = true;
            match event {
                Err(err) => {
                    self.message.replace(err.to_string());
                    self.waiting.take();
                    self.repo_busy.set(false);
                }
                Ok(snapshot) => {
                    self.set_free(snapshot.free);
                    self.indexes.replace(snapshot.indexes);
                    self.server.replace(snapshot.server);
                    self.address.set(snapshot.address);
                    let before = self.entries.replace(snapshot.entries);
                    let previous: HashSet<_> = before
                        .iter()
                        .filter(|e| e.ready())
                        .map(|e| e.id.as_str())
                        .collect();
                    if let Some(e) = self.entries.borrow().iter().find(|e| {
                        e.ready()
                            && !matches!(e.model.provider, Provider::Local { .. })
                            && !previous.contains(e.id.as_str())
                    }) {
                        self.message
                            .replace(format!("Скачано и проверено  ·  {}", e.model.title));
                    }
                    let waiting = self.waiting.borrow().clone();
                    if let Some(query) = waiting {
                        match snapshot.lookups.get(&query) {
                            None | Some(Lookup::Pending) => (),
                            Some(result) => {
                                self.waiting.take();
                                self.repo_busy.set(false);
                                match result {
                                    Lookup::Found(ids) => {
                                        self.results.replace(Some(ids.iter().cloned().collect()));
                                        self.page.set(0);
                                        self.message.take();
                                    }
                                    Lookup::Error(text) => {
                                        self.message.replace(text.clone());
                                    }
                                    Lookup::Pending => unreachable!(),
                                }
                            }
                        }
                    }
                }
            }
        }
        if changed {
            self.refresh()
        }
    }

    fn refresh(&self) {
        let entries = self.entries.borrow();
        let tab = self.tab.get();
        let query = self.query.get();
        let provider = self.provider.get();
        let repo = Query::parse(&query, &provider);
        let server = self.server.borrow();
        let results = self.results.borrow();
        let live = |e: &Entry| server.running(e.file_key.as_deref()) == Some(true);
        let running = entries.iter().filter(|e| live(e)).count();
        self.running_title.set(label("Работают", running));
        self.checking
            .set(entries.iter().any(|e| matches!(e.check, Check::Checking)));
        self.search_hint.set(if tab != "catalog" {
            "Поиск по названию или квантизации".into()
        } else {
            match provider.as_str() {
                "ms" => "ModelScope · автор/репозиторий".into(),
                "ollama" => "Ollama · модель:тег".into(),
                "https" => {
                    if self.indexes.borrow().is_empty() {
                        "Добавьте каталог через --repository".into()
                    } else {
                        "Имя HTTPS-каталога".into()
                    }
                }
                _ => "Поиск по модели, квантизации или автор/репозиторий".into(),
            }
        });
        let queue = entries.iter().filter(|e| e.status.in_queue()).count();
        let local = entries
            .iter()
            .filter(|e| matches!(e.status, Status::Ready))
            .count();
        self.queue_title.set(label("Загрузки", queue));
        self.library_title.set(label("На диске", local));
        self.show_repo.set(tab == "catalog" && repo.is_some());
        self.several_indexes
            .set(tab == "catalog" && provider == "https" && self.indexes.borrow().len() > 1);
        self.repo_text.set(
            if self.repo_busy.get() {
                "Ищем…"
            } else {
                "Открыть"
            }
            .into(),
        );
        let (heading, empty) = match tab.as_str() {
            "queue" => ("Загрузки", "Очередь пуста"),
            "library" => ("На диске", "Скачанных моделей пока нет"),
            "running" => (
                "Работают",
                match &*server {
                    Server::Offline => "Локальный сервер недоступен",
                    Server::Protected => "Сервер требует ключ доступа",
                    Server::Incompatible => "Сервер не сообщает данные о файлах",
                    Server::Unknown => "Статус сервера пока неизвестен",
                    Server::Online { .. } => "Сервер не запустил модели из библиотеки",
                },
            ),
            _ => ("Каталог GGUF", "В каталоге нет моделей"),
        };
        let mut visible: Vec<_> =
            entries
                .iter()
                .filter(|e| {
                    let show = match tab.as_str() {
                        "queue" => e.status.in_queue(),
                        "library" => matches!(e.status, Status::Ready),
                        "running" => live(e),
                        _ => {
                            if results.is_some() {
                                true
                            } else {
                                e.model.provider.kind() == provider
                            }
                        }
                    };
                    show && match results.as_ref() {
                        Some(ids) => ids.contains(&e.id),
                        None => e.model.matches(&query) || repo.as_ref().is_some_and(|r| match r {
                            Query::ModelScope(name) | Query::HuggingFace(name) => {
                                e.model.repository.eq_ignore_ascii_case(name)
                            }
                            Query::Ollama(name, tag) => {
                                e.model.repository == *name
                                    && matches!(&e.model.provider,Provider::Ollama{tag:t} if t==tag)
                            }
                            Query::Index(alias) => e.model.provider.name() == alias,
                        }),
                    }
                })
                .collect();
        if tab == "library" || tab == "running" {
            visible.sort_by_cached_key(|e| (!live(e), e.model.title.to_lowercase()));
        } else if tab == "queue" {
            visible.sort_by_key(|e| {
                (
                    match e.status {
                        Status::Busy(_) => 0,
                        Status::Queued => 1,
                        _ => 2,
                    },
                    e.order,
                )
            });
        }
        let count = visible.len();
        let pages = count.div_ceil(PAGE_SIZE).max(1);
        self.page.set(self.page.get().min(pages - 1));
        let page = self.page.get();
        self.more.set(page + 1 < pages);
        self.previous.set(page > 0);
        let suffix = if pages > 1 {
            format!("  ·  {} / {pages}", page + 1)
        } else {
            String::new()
        };
        self.heading.set(format!("{heading}  ·  {count}{suffix}"));
        self.empty.set(
            if self.repo_busy.get() {
                "Получаем список файлов…"
            } else if !query.is_empty() {
                "Ничего не найдено"
            } else {
                empty
            }
            .into(),
        );
        let visible = &visible[page * PAGE_SIZE..count.min((page + 1) * PAGE_SIZE)];
        let selected = visible
            .iter()
            .find(|e| e.id == *self.current.borrow())
            .or_else(|| visible.first());
        let current = selected.map_or("", |e| &e.id);
        if current != *self.current.borrow() {
            self.current.replace(current.to_owned());
            self.confirm.take();
        }
        let width = self.window_width.get();
        let title_limit = ((width - 532).max(112) / 9).min(60) as usize;
        self.items.set(
            visible
                .iter()
                .map(|e| Item {
                    id: e.id.clone(),
                    title: short(&e.model.title, title_limit),
                    accessible: format!(
                        "{} · {} · {}",
                        e.model.title,
                        e.subtitle(&server),
                        e.size_label()
                    ),
                    size: e.size_label(),
                    detail: short(&e.subtitle(&server), title_limit + 8),
                    selected: e.id == current,
                })
                .collect(),
        );
        self.selected.set(selected.is_some());
        if let Some(entry) = selected {
            self.details(entry)
        } else {
            self.ready.set(false);
            self.needs_space.set(false);
            self.can_cancel.set(false);
        }
        self.idle_text.set(
            if !query.is_empty() {
                "Попробуйте другой запрос"
            } else {
                "Выберите модель в каталоге"
            }
            .into(),
        );
        self.idle_action.set(
            if !query.is_empty() {
                "Сбросить поиск"
            } else {
                "Перейти в каталог"
            }
            .into(),
        );
        let message = self.message.borrow();
        let path = self.root.to_string_lossy();
        let footer = if !message.is_empty() {
            message.clone()
        } else if let Some(active) = entries
            .iter()
            .find(|e| e.id != current && matches!(e.status, Status::Busy(_)))
        {
            format!("{}  ·  {}", active.model.title, active.subtitle(&server))
        } else {
            path.to_string()
        };
        self.storage
            .set(short(&footer, ((width - 422).max(150) / 8) as usize));
    }

    fn details(&self, entry: &Entry) {
        let m = &entry.model;
        let total = m.size();
        self.title.set(short(&m.title, 25));
        self.source.set(short(&m.repository, 38));
        self.quant.set(format!(
            "{}  ·  {}",
            short(m.quant(), 18),
            entry.size_label()
        ));
        self.show_origin.set(sources::homepage(m).is_some());
        self.origin_text
            .set(format!("Открыть · {}", m.provider.name()));
        self.probe_text.set(
            if matches!(entry.check, Check::Checking) {
                "Проверяю…"
            } else {
                "Проверить запуск"
            }
            .into(),
        );
        self.stats.set(if m.parts() == 1 {
            "1 файл GGUF".into()
        } else {
            format!("Частей GGUF — {}", m.parts())
        });
        if matches!(m.provider, Provider::Server { .. }) {
            self.source.set("Модель вне библиотеки".into());
            self.stats.set(
                self.address
                    .get()
                    .map_or_else(String::new, |addr| addr.to_string()),
            );
            self.revision.set(String::new());
            self.hash.set(String::new());
        } else if let Provider::Local { path, source, .. } = &m.provider {
            self.source.set(format!("Локальная модель · {source}"));
            self.revision.set(short(&path.to_string_lossy(), 36));
            self.hash.set(String::new());
        } else {
            self.revision.set(format!(
                "{}   {}",
                if matches!(m.provider, Provider::Ollama { .. }) {
                    "Слой"
                } else {
                    "Ревизия"
                },
                &m.revision[..12]
            ));
            let part = match entry.status {
                Status::Busy(p) => p.part,
                _ => 1,
            };
            self.hash
                .set(format!("SHA-256   {}…", &m.files[part - 1].sha256[..16]));
        }
        self.can_cancel.set(entry.status.in_queue());
        self.ready.set(matches!(entry.status, Status::Ready));
        self.cancel_text.set(
            if self.confirm.borrow().as_ref() == Some(&entry.id) {
                "Удалить недокачанные файлы?"
            } else {
                "Отменить загрузку"
            }
            .into(),
        );
        let mut note = String::new();
        let mut subnote = String::new();
        let mut bar = false;
        let (mut status, mut action) = match &entry.status {
            Status::Available => ("Можно скачать".into(), "Скачать"),
            Status::Queued => ("В очереди".into(), "Приостановить"),
            Status::Serving => {
                note = "Путь к файлу неизвестен".into();
                subnote = "Добавьте папку через --library".into();
                ("Работает в Allpaka".into(), "Копировать имя модели")
            }
            Status::Ready => {
                let running = self.server.borrow().running(entry.file_key.as_deref());
                let text = if running == Some(true) {
                    "Работает в Allpaka"
                } else {
                    entry.check.label()
                };
                if running == Some(true) {
                    note = match entry.check {
                        Check::Unknown => "Без отдельной проверки".into(),
                        _ => entry.check.label().into(),
                    };
                } else {
                    note = match *self.server.borrow() {
                        Server::Online { .. } => "Сейчас не запущена",
                        Server::Protected => "Сервер требует ключ доступа",
                        Server::Offline => "Локальный сервер недоступен",
                        Server::Unknown | Server::Incompatible => "Статус сервера неизвестен",
                    }
                    .into();
                }
                match &entry.check {
                    Check::Failed { error, .. } => {
                        subnote = short(error, 36);
                    }
                    Check::Passed { architecture, .. } => {
                        subnote = format!("{} · проверка генерации", short(architecture, 13));
                    }
                    Check::Unknown | Check::Checking => (),
                }
                (text.into(), "Копировать команду запуска")
            }
            Status::Busy(p) => {
                let pct = percent(p.bytes, total);
                bar = true;
                note = format!("{} из {}", size(p.bytes), size(total));
                if p.rate > 0 {
                    subnote = format!(
                        "{}/с  ·  осталось {}",
                        size(p.rate),
                        seconds(total.saturating_sub(p.bytes) / p.rate)
                    );
                } else if m.files.len() > 1 {
                    subnote = format!("Часть {} из {}", p.part, m.files.len());
                }
                (format!("{}  ·  {pct}%", phase(p.phase)), "Пауза")
            }
            Status::Paused => {
                bar = entry.bytes > 0;
                note = format!("Сохранено {} из {}", size(entry.bytes), size(total));
                ("Приостановлено".into(), "Продолжить")
            }
            Status::Failed(error) => {
                if error.chars().count() > 36 {
                    let (first, rest) = error
                        .char_indices()
                        .take(37)
                        .filter(|(_, ch)| ch.is_whitespace())
                        .last()
                        .map_or((error.as_str(), ""), |(at, _)| error.split_at(at));
                    note = short(first, 36);
                    subnote = short(rest.trim(), 36);
                } else {
                    note = error.clone();
                }
                if entry.bytes > 0 && subnote.is_empty() {
                    subnote = format!("Сохранено {}", size(entry.bytes))
                }
                ("Ошибка загрузки".into(), "Повторить")
            }
        };
        let missing = if matches!(
            entry.status,
            Status::Available | Status::Paused | Status::Failed(_)
        ) {
            total
                .saturating_sub(entry.bytes)
                .saturating_sub(self.available.get().unwrap_or(u64::MAX))
        } else {
            0
        };
        self.needs_space.set(missing > 0);
        if missing > 0 {
            status = format!("Не хватает {} на диске", size(missing));
            note = "Освободите место для модели".into();
            subnote.clear();
            action = "Проверить место";
        }
        self.transfer.set(bar);
        self.progress
            .set((entry.bytes.saturating_mul(288) / total.max(1)).clamp(1, 288) as i32);
        self.note.set(note);
        self.subnote.set(subnote);
        self.status.set(status);
        self.action.set(
            if missing == 0 && matches!(entry.status, Status::Available) {
                format!("Скачать  ·  {}", size(total))
            } else {
                action.into()
            },
        );
    }

    fn filter(&self) {
        self.waiting.take();
        self.results.take();
        self.repo_busy.set(false);
        self.page.set(0);
        self.confirm.take();
        self.message.take();
        self.refresh();
    }
    fn change_provider(&self) {
        self.query.set(if self.provider.get() == "https" {
            self.indexes.borrow().first().cloned().unwrap_or_default()
        } else {
            String::new()
        });
        self.filter();
    }
    fn next_index(&self) {
        let indexes = self.indexes.borrow();
        if indexes.len() > 1 {
            let current = self.query.get();
            let next = indexes
                .iter()
                .position(|s| *s == current)
                .map_or(0, |i| (i + 1) % indexes.len());
            self.query.set(indexes[next].clone());
            self.filter();
        }
    }
    fn reload(&self) {
        self.message.take();
        self.send(Action::Refresh)
    }
    fn probe(&self) {
        if self.ready.get() && !self.checking.get() {
            self.message.take();
            self.send(Action::Probe(self.current.borrow().clone()));
        }
    }
    fn navigate(&self) {
        self.clear()
    }
    fn clear(&self) {
        self.query.set(String::new());
        self.filter()
    }
    fn show_catalog(&self) {
        if self.query.get().is_empty() {
            self.tab.set("catalog".into());
            self.provider.set("hf".into());
        }
        self.clear()
    }
    fn previous_page(&self) {
        self.page.set(self.page.get().saturating_sub(1));
        self.refresh();
    }
    fn next_page(&self) {
        self.page.set(self.page.get() + 1);
        self.refresh();
    }

    fn toggle_theme(&self) {
        self.light.set(!self.light.get());
    }
    fn choose(&self) {
        let current = self.current.borrow().clone();
        if let Some(item) = self
            .items
            .get()
            .into_iter()
            .find(|i| i.selected && i.id != current)
        {
            self.current.replace(item.id);
            self.confirm.take();
            self.message.take();
            self.refresh();
        }
    }
    fn send(&self, command: Action) {
        if !self.queue.send(command) {
            self.message
                .replace("Очередь недоступна. Перезапустите менеджер".into());
        }
        self.refresh();
    }
    fn lookup(&self) {
        if !self.show_repo.get() || self.repo_busy.get() {
            return;
        }
        let query = self.query.get();
        if let Some(repo) = Query::parse(&query, &self.provider.get()) {
            let key = repo.canonical();
            self.waiting.replace(Some(key.clone()));
            self.repo_busy.set(true);
            self.message.take();
            self.send(Action::Lookup(key));
        }
    }
    fn perform(&self) {
        self.confirm.take();
        self.message.take();
        if self.needs_space.get() {
            self.set_free(fs2::available_space(&self.root).ok());
            self.refresh();
            return;
        }
        let Some(model) = self.selected_model() else {
            return;
        };
        let status = self
            .entries
            .borrow()
            .iter()
            .find(|e| e.id == model.id())
            .unwrap()
            .status
            .clone();
        match status {
            Status::Available | Status::Paused | Status::Failed(_) => {
                self.send(Action::Start(model.id()))
            }
            Status::Queued | Status::Busy(_) => self.send(Action::Pause(model.id())),
            Status::Ready => self.copy(true),
            Status::Serving => self.copy(false),
        }
    }
    pub fn dismiss(&self) {
        if self.confirm.take().is_none() {
            self.clear()
        } else {
            self.refresh()
        }
    }
    fn cancel(&self) {
        let Some(model) = self.selected_model() else {
            return;
        };
        if !self.can_cancel.get() {
            return;
        }
        if self.confirm.take() == Some(model.id()) {
            self.send(Action::Cancel(model.id()));
        } else {
            self.confirm.replace(Some(model.id()));
            self.refresh();
        }
    }
    fn folder(&self) {
        let path = if self.ready.get() {
            self.selected_model()
                .and_then(|model| model.path(&self.root)?.parent().map(Path::to_owned))
                .unwrap_or_else(|| self.root.clone())
        } else {
            self.root.clone()
        };
        self.open_target(path);
    }
    fn origin(&self) {
        if let Some(url) = self.selected_model().as_ref().and_then(sources::homepage) {
            self.open_target(url)
        }
    }
    fn open_target(&self, target: impl AsRef<std::ffi::OsStr>) {
        #[cfg(feature = "native")]
        if open::that_detached(target).is_err() {
            self.message
                .replace("Не удалось открыть. Проверьте путь и приложения".into());
            self.refresh();
        }
        #[cfg(not(feature = "native"))]
        let _ = target;
    }
    fn copy_path(&self) {
        self.copy(false)
    }
    fn copy(&self, command: bool) {
        let Some(model) = self.selected_model() else {
            return;
        };
        let name_only = matches!(model.provider, Provider::Server { .. });
        let result = (|| -> Result<()> {
            let text = if name_only {
                model.title.clone()
            } else {
                let path = model.path(&self.root).context("Путь к файлу неизвестен")?;
                anyhow::ensure!(path.is_file(), "Файл перемещён или удалён");
                let path = path.to_str().context("Путь не в кодировке UTF-8")?;
                if command {
                    serve_command(path, self.address.get())
                } else {
                    path.to_string()
                }
            };
            #[cfg(feature = "native")]
            {
                let mut clipboard = self.clipboard.borrow_mut();
                if clipboard.is_none() {
                    *clipboard =
                        Some(arboard::Clipboard::new().context("Нет доступа к буферу обмена")?)
                }
                clipboard
                    .as_mut()
                    .unwrap()
                    .set_text(text)
                    .context("Не удалось скопировать")?;
            }
            #[cfg(not(feature = "native"))]
            let _ = text;
            Ok(())
        })();
        self.message.replace(match result {
            Ok(()) if name_only => "Имя модели скопировано".into(),
            Ok(()) if command => "Команда allpaka serve скопирована".into(),
            Ok(()) => "Путь к GGUF скопирован".into(),
            Err(e) => e.to_string(),
        });
        self.refresh();
    }
}

fn quote(arg: &str) -> String {
    #[cfg(windows)]
    let escaped = arg.replace('\'', "''");
    #[cfg(not(windows))]
    let escaped = arg.replace('\'', "'\\''");
    format!("'{escaped}'")
}

pub(crate) fn serve_command(path: &str, address: Option<std::net::SocketAddr>) -> String {
    let engine = crate::health::engine()
        .ok()
        .and_then(|p| p.to_str().map(quote));
    #[cfg(windows)]
    let engine = engine.map(|p| format!("& {p}"));
    let engine = engine.unwrap_or_else(|| "allpaka".into());
    let addr = address.map_or_else(|| "127.0.0.1:8099".into(), |a| a.to_string());
    format!(
        "{engine} serve --model {} --bind {}",
        quote(path),
        quote(&addr)
    )
}

#[allow(dead_code, unused_variables, clippy::all)]
mod generated {
    include!(concat!(env!("OUT_DIR"), "/downloads.rs"));
}
pub use generated::Downloads;

#[cfg(test)]
mod tests;
