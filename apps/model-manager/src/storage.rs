//! All disk mutation is confined to the manager's staging directory.
//! A single directory rename publishes a fully verified set of GGUF parts.
use crate::catalog::{Model, Part};
use anyhow::{ensure, Context, Result};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

const MANIFEST: &str = "allpaka.json";
const STAGING: &str = ".allpaka-downloads";
const MANIFEST_LIMIT: u64 = 512 * 1024;

pub struct Store {
    root: PathBuf,
    staging: PathBuf,
    _lock: File,
}

/// Private metadata only. Writes use a new regular file in the locked staging
/// directory and replace an old record without following its target.
pub fn metadata<T: serde::de::DeserializeOwned>(root: &Path, name: &str) -> Result<T> {
    let dir = root.join(STAGING);
    real_dir(&dir)?;
    let path = dir.join(name);
    ensure!(
        length(&path)? <= MANIFEST_LIMIT,
        "Слишком большой служебный файл"
    );
    let file = file_options().read(true).open(path)?;
    Ok(serde_json::from_reader(file.take(MANIFEST_LIMIT + 1))?)
}

pub struct Saved {
    pub model: Model,
    pub published: bool,
    pub bytes: u64,
}

fn real_dir(path: &Path) -> Result<()> {
    ensure!(
        path.symlink_metadata()?.is_dir(),
        "Ожидалась папка без символьных ссылок"
    );
    Ok(())
}

fn exists(path: &Path) -> Result<bool> {
    match path.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

fn file_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(rustix::fs::OFlags::NOFOLLOW.bits() as i32);
    }
    options
}

fn length(path: &Path) -> Result<u64> {
    let meta = path.symlink_metadata()?;
    ensure!(meta.is_file(), "Ожидался обычный файл без ссылок");
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.nlink() == 1, "Файл связан с другой папкой");
    }
    Ok(meta.len())
}

fn read_model(dir: &Path) -> Result<Model> {
    real_dir(dir)?;
    let path = dir.join(MANIFEST);
    ensure!(
        length(&path)? <= MANIFEST_LIMIT,
        "Слишком большой манифест модели"
    );
    let source = file_options().read(true).open(path)?;
    let model: Model = serde_json::from_reader(source.take(MANIFEST_LIMIT + 1))?;
    model.validate()?;
    ensure!(
        dir.file_name() == Some(model.id().as_ref()),
        "Папка не соответствует модели"
    );
    Ok(model)
}

impl Store {
    pub fn open(root: &Path) -> Result<Self> {
        fs::create_dir_all(root).context("Не удалось создать папку моделей")?;
        let root = root.canonicalize()?;
        let staging = root.join(STAGING);
        if !exists(&staging)? {
            fs::create_dir(&staging)?
        }
        real_dir(&staging)?;
        let lock_path = staging.join("manager.lock");
        if exists(&lock_path)? {
            length(&lock_path)?;
        }
        let lock = file_options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(lock_path)?;
        lock.try_lock()
            .context("Для этой папки уже открыт менеджер загрузок")?;
        Ok(Self {
            root,
            staging,
            _lock: lock,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn available(&self) -> Option<u64> {
        fs2::available_space(&self.root).ok()
    }

    pub fn clear_contact(&self) -> Result<()> {
        real_dir(&self.staging)?;
        let path = self.staging.join("control.json");
        if exists(&path)? {
            length(&path)?;
            fs::remove_file(path)?;
        }
        Ok(())
    }

    pub fn record(&self, name: &str, data: &impl serde::Serialize) -> Result<()> {
        real_dir(&self.staging)?;
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce)
            .map_err(|_| anyhow::anyhow!("Не удалось создать идентификатор записи"))?;
        let path = self
            .staging
            .join(format!("record-{:016x}.tmp", u64::from_le_bytes(nonce)));
        let mut options = file_options();
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.create_new(true).write(true).open(&path)?;
        let result = (|| -> Result<()> {
            serde_json::to_writer(&file, data)?;
            drop(file);
            fs::rename(&path, self.staging.join(name))?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(path);
        }
        result
    }

    pub fn scan(&self) -> Result<(Vec<Saved>, usize)> {
        let mut jobs = Vec::new();
        let mut invalid = 0;
        let mut seen = HashSet::new();
        for (base, published) in [(&self.root, true), (&self.staging, false)] {
            for entry in fs::read_dir(base)? {
                let entry = entry?;
                let name = entry.file_name();
                let Some(id) = name.to_str().and_then(|s| s.strip_prefix("gguf-")) else {
                    continue;
                };
                if id.len() != 24 || !id.bytes().all(|b| b.is_ascii_hexdigit()) {
                    continue;
                }
                let dir = entry.path();
                let restore = || -> Result<Saved> {
                    let model = read_model(&dir)?;
                    let bytes = bytes(&dir, &model)?;
                    ensure!(
                        !published || bytes == model.size(),
                        "Неверный размер сохранённого файла"
                    );
                    Ok(Saved {
                        model,
                        published,
                        bytes,
                    })
                };
                match restore() {
                    // A stale staging directory must never mask a completed download.
                    Ok(job) if seen.insert(job.model.id()) => jobs.push(job),
                    _ => invalid += 1,
                }
            }
        }
        Ok((jobs, invalid))
    }

    fn pending(&self, model: &Model) -> Result<PathBuf> {
        real_dir(&self.staging)?;
        let dir = self.staging.join(model.id());
        let saved = read_model(&dir)?;
        ensure!(
            saved.repository == model.repository
                && saved.revision == model.revision
                && saved.files == model.files,
            "Манифест загрузки изменился"
        );
        Ok(dir)
    }

    pub fn pending_bytes(&self, model: &Model) -> Result<u64> {
        bytes(&self.pending(model)?, model)
    }

    pub fn published(&self, model: &Model) -> bool {
        let dir = self.root.join(model.id());
        read_model(&dir).is_ok_and(|saved| saved.files == model.files)
            && bytes(&dir, model).is_ok_and(|n| n == model.size())
    }

    /// Do not publish or remove files that were not in this job's manifest.
    fn check_contents(&self, model: &Model) -> Result<PathBuf> {
        let dir = self.pending(model)?;
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name();
            ensure!(
                name == MANIFEST || model.files.iter().any(|f| f.name() == name),
                "В папке загрузки есть посторонние файлы"
            );
            length(&entry.path())?;
        }
        Ok(dir)
    }

    pub fn prepare(&self, model: &Model) -> Result<PathBuf> {
        model.validate()?;
        real_dir(&self.staging)?;
        ensure!(
            !exists(&self.root.join(model.id()))?,
            "Папка назначения уже существует"
        );
        let dir = self.staging.join(model.id());
        if !exists(&dir)? {
            fs::create_dir(&dir)?;
            let write = || -> Result<()> {
                let file = File::create_new(dir.join(MANIFEST))?;
                serde_json::to_writer(&file, model)?;
                file.sync_all()?;
                Ok(())
            };
            if let Err(e) = write() {
                let _ = fs::remove_file(dir.join(MANIFEST));
                let _ = fs::remove_dir(&dir);
                return Err(e);
            }
        }
        self.pending(model)
    }

    pub fn publish(&self, model: &Model) -> Result<()> {
        let dir = self.check_contents(model)?;
        ensure!(
            bytes(&dir, model)? == model.size(),
            "Загружены не все части"
        );
        let target = self.root.join(model.id());
        ensure!(!exists(&target)?, "Папка назначения уже существует");
        #[cfg(any(target_vendor = "apple", target_os = "linux", target_os = "android"))]
        {
            use rustix::fs::{renameat_with, RenameFlags, CWD};
            renameat_with(CWD, &dir, CWD, &target, RenameFlags::NOREPLACE)?;
        }
        #[cfg(not(any(target_vendor = "apple", target_os = "linux", target_os = "android")))]
        fs::rename(dir, target)?;
        Ok(())
    }

    /// Never recurse into an unknown directory or remove a published model.
    pub fn discard(&self, model: &Model) -> Result<()> {
        ensure!(!self.published(model), "Модель уже сохранена");
        real_dir(&self.staging)?;
        if !exists(&self.staging.join(model.id()))? {
            return Ok(());
        }
        let dir = self.check_contents(model)?;
        for part in &model.files {
            let path = dir.join(part.name());
            if exists(&path)? {
                length(&path)?;
                fs::remove_file(path)?;
            }
        }
        fs::remove_file(dir.join(MANIFEST))?;
        fs::remove_dir(dir)?;
        Ok(())
    }
}

pub fn part_size(dir: &Path, part: &Part) -> Result<u64> {
    let path = dir.join(part.name());
    if !exists(&path)? {
        return Ok(0);
    }
    let size = length(&path)?;
    ensure!(size <= part.size, "Локальный файл больше оригинала");
    Ok(size)
}
pub fn bytes(dir: &Path, model: &Model) -> Result<u64> {
    model.files.iter().map(|f| part_size(dir, f)).sum()
}

pub fn append(dir: &Path, part: &Part, offset: u64) -> Result<File> {
    real_dir(dir)?;
    let path = dir.join(part.name());
    let file = if exists(&path)? {
        ensure!(length(&path)? == offset, "Размер файла изменился");
        file_options().append(true).open(path)?
    } else {
        ensure!(offset == 0, "Часть файла исчезла");
        file_options().create_new(true).append(true).open(path)?
    };
    ensure!(file.metadata()?.len() == offset, "Размер файла изменился");
    Ok(file)
}

pub fn read_part(dir: &Path, part: &Part) -> Result<File> {
    real_dir(dir)?;
    ensure!(part_size(dir, part)? == part.size, "Неполный файл");
    Ok(file_options().read(true).open(dir.join(part.name()))?)
}
