//! A download is pinned to one repository revision and the LFS hashes of all its parts.
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const MAX_SHARDS: usize = 256;
const MAX_FILES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Model {
    #[serde(default)]
    pub provider: Provider,
    pub title: String,
    pub repository: String,
    pub revision: String,
    pub files: Vec<Part>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Provider {
    #[default]
    HuggingFace,
    ModelScope,
    Ollama {
        tag: String,
    },
    Https {
        alias: String,
        index_key: String,
    },
    Local {
        path: PathBuf,
        key: String,
        source: String,
        parts: usize,
    },
    Server {
        key: String,
    },
}

impl Provider {
    pub fn name(&self) -> &str {
        match self {
            Self::HuggingFace => "Hugging Face",
            Self::ModelScope => "ModelScope",
            Self::Ollama { .. } => "Ollama",
            Self::Https { alias, .. } => alias,
            Self::Local { source, .. } => source,
            Self::Server { .. } => "Allpaka",
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::HuggingFace => "hf",
            Self::ModelScope => "ms",
            Self::Ollama { .. } => "ollama",
            Self::Https { .. } => "https",
            Self::Local { .. } => "local",
            Self::Server { .. } => "server",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub source: String,
    pub size: u64,
    pub sha256: String,
}

fn hex(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|c| c.is_ascii_hexdigit())
}

pub fn safe_segment(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 196
        && !name.starts_with('.')
        && !name.ends_with('.')
        && !name.contains("..")
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

pub fn repository(value: &str) -> Option<&str> {
    let value = value.trim();
    let value = value
        .strip_prefix("https://huggingface.co/")
        .unwrap_or(value)
        .trim_end_matches('/');
    let (org, repo) = value.split_once('/')?;
    (safe_segment(org) && safe_segment(repo)).then_some(value)
}

impl Part {
    pub fn name(&self) -> &str {
        self.source.rsplit('/').next().unwrap_or_default()
    }

    fn valid(&self) -> bool {
        let stem = self
            .name()
            .split('.')
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        self.source.len() <= 512
            && self.source.split('/').all(safe_segment)
            && !matches!(stem.as_str(), "CON" | "NUL" | "AUX" | "PRN")
            && !(stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && stem.as_bytes()[3].is_ascii_digit())
            && self.name().to_ascii_lowercase().ends_with(".gguf")
            && (24..=1_u64 << 42).contains(&self.size)
            && hex(&self.sha256, 64)
    }
}

// Parse the standard <base>-00001-of-00002.gguf convention, including nested paths.
fn shard(source: &str) -> Result<(&str, usize, usize)> {
    let stem = source
        .get(..source.len().saturating_sub(5))
        .context("Неверное имя GGUF")?;
    let Some((prefix, total)) = stem.rsplit_once("-of-") else {
        return Ok((stem, 1, 1));
    };
    if !total.bytes().all(|n| n.is_ascii_digit()) {
        return Ok((stem, 1, 1));
    }
    let (base, index) = prefix.rsplit_once('-').context("Неверный номер части")?;
    ensure!(
        index.len() == 5 && total.len() == 5 && index.bytes().all(|n| n.is_ascii_digit()),
        "Неверное имя части GGUF"
    );
    let (index, total) = (index.parse()?, total.parse()?);
    ensure!(
        (1..=MAX_SHARDS).contains(&total) && (1..=total).contains(&index),
        "Неверное число частей"
    );
    Ok((base, index, total))
}

impl Model {
    pub fn local(file: allpaka_model_hub::discovery::Local) -> Self {
        let name = file
            .path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        Self {
            provider: Provider::Local {
                path: file.path,
                key: file.file_key,
                source: file.source.into(),
                parts: file.parts,
            },
            repository: file.source.into(),
            title: file.name,
            revision: String::new(),
            files: vec![Part {
                source: name,
                size: file.bytes,
                sha256: String::new(),
            }],
        }
    }
    pub fn path(&self, root: &Path) -> Option<PathBuf> {
        match &self.provider {
            Provider::Local { path, .. } => Some(path.clone()),
            Provider::Server { .. } => None,
            _ => Some(root.join(self.id()).join(self.files.first()?.name())),
        }
    }
    pub fn parts(&self) -> usize {
        match &self.provider {
            Provider::Local { parts, .. } => *parts,
            _ => self.files.len(),
        }
    }
    pub fn validate(&self) -> Result<()> {
        let revision_ok = match &self.provider {
            Provider::HuggingFace | Provider::ModelScope => hex(&self.revision, 40),
            Provider::Ollama { tag } => {
                safe_segment(tag)
                    && hex(&self.revision, 64)
                    && self.files.len() == 1
                    && self.revision == self.files[0].sha256
            }
            Provider::Https { alias, index_key } => {
                safe_segment(alias)
                    && hex(index_key, 64)
                    && (hex(&self.revision, 40) || hex(&self.revision, 64))
            }
            Provider::Local { .. } | Provider::Server { .. } => false,
        };
        ensure!(
            repository(&self.repository) == Some(self.repository.as_str()) && revision_ok,
            "Неверный репозиторий или ревизия"
        );
        ensure!(
            !self.title.is_empty()
                && self.title.len() <= 256
                && !self.title.chars().any(char::is_control),
            "Неверное название модели"
        );
        ensure!(
            (1..=MAX_SHARDS).contains(&self.files.len()),
            "Нет файлов GGUF или слишком много частей"
        );
        let mut prefix = None;
        for (i, part) in self.files.iter().enumerate() {
            ensure!(part.valid(), "Неверное имя, размер или SHA-256 файла GGUF");
            let (base, index, total) = shard(&part.source)?;
            ensure!(
                total == self.files.len() && index == i + 1 && *prefix.get_or_insert(base) == base,
                "Неполный комплект GGUF"
            );
        }
        Ok(())
    }

    /// Display names never become paths. A new revision gets its own directory.
    pub fn id(&self) -> String {
        let mut hash = Sha256::new();
        match &self.provider {
            Provider::Local { key, .. } => return format!("local-{}", &key[..24]),
            Provider::Server { key } => return format!("server-{key:.24}"),
            // Preserve existing download and resume directories.
            Provider::HuggingFace => (),
            provider => {
                hash.update(serde_json::to_vec(provider).expect("serializable provider"));
                hash.update([0]);
            }
        }
        for field in std::iter::once(self.repository.as_str())
            .chain(std::iter::once(self.revision.as_str()))
            .chain(
                self.files
                    .iter()
                    .flat_map(|f| [f.source.as_str(), f.sha256.as_str()]),
            )
        {
            hash.update(field.as_bytes());
            hash.update([0]);
        }
        format!("gguf-{:.24}", format!("{:x}", hash.finalize()))
    }

    pub fn size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    pub fn quant(&self) -> &str {
        let name = self.files.first().map_or(self.title.as_str(), Part::name);
        let stem = shard(name).map(|(s, _, _)| s).unwrap_or(name);
        if let Some((_, quant)) = stem.rsplit_once("-UD-") {
            return &stem[stem.len() - quant.len() - 3..];
        }
        let quant = stem.rsplit(['-', '.']).next().unwrap_or(stem);
        if quant.starts_with('Q')
            || quant.starts_with("IQ")
            || matches!(quant, "F32" | "F16" | "BF16")
        {
            quant
        } else {
            "GGUF"
        }
    }

    pub fn matches(&self, query: &str) -> bool {
        let text = format!(
            "{} {} {} {}",
            self.title,
            self.repository,
            self.files.first().map_or("", |p| p.source.as_str()),
            self.provider.name()
        )
        .to_lowercase();
        query
            .split_whitespace()
            .all(|word| text.contains(&word.to_lowercase()))
    }
}

pub fn bundled() -> Result<Vec<Model>> {
    let models: Vec<Model> = serde_json::from_str(include_str!("../catalog.json"))?;
    let mut seen = BTreeSet::new();
    for model in &models {
        model.validate()?;
        ensure!(seen.insert(model.id()), "Повтор модели в каталоге");
    }
    Ok(models)
}

#[derive(Deserialize)]
struct Metadata {
    sha: String,
    siblings: Vec<Sibling>,
}
#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    lfs: Option<Lfs>,
}
#[derive(Deserialize)]
struct Lfs {
    size: u64,
    sha256: String,
}

pub fn from_hub(repo: &str, json: &[u8]) -> Result<Vec<Model>> {
    let meta: Metadata =
        serde_json::from_slice(json).context("Не удалось прочитать сведения Hugging Face")?;
    ensure!(
        meta.siblings.len() <= MAX_FILES && hex(&meta.sha, 40),
        "Слишком много файлов или нет ревизии"
    );
    let parts = meta.siblings.into_iter().filter_map(|file| {
        let lfs = file.lfs?;
        Some(Part {
            source: file.rfilename,
            size: lfs.size,
            sha256: lfs.sha256.to_ascii_lowercase(),
        })
    });
    group_parts(Provider::HuggingFace, repo, &meta.sha, parts)
}

pub fn group_parts(
    provider: Provider,
    repo: &str,
    revision: &str,
    parts: impl IntoIterator<Item = Part>,
) -> Result<Vec<Model>> {
    let mut groups: BTreeMap<String, Vec<Part>> = BTreeMap::new();
    for part in parts {
        if !part.valid() || part.name().to_ascii_lowercase().contains("mmproj") {
            continue;
        }
        let Ok((base, _, _)) = shard(&part.source) else {
            continue;
        };
        groups.entry(base.to_owned()).or_default().push(part);
    }
    let mut result = Vec::new();
    for (_, mut files) in groups {
        files.sort_by(|a, b| a.source.cmp(&b.source));
        let model = Model {
            provider: provider.clone(),
            title: repo
                .rsplit('/')
                .next()
                .unwrap_or(repo)
                .trim_end_matches("-GGUF")
                .to_string(),
            repository: repo.to_owned(),
            revision: revision.to_string(),
            files,
        };
        if model.validate().is_ok() {
            result.push(model)
        }
    }
    if result.is_empty() {
        bail!("В репозитории нет полных GGUF с SHA-256")
    }
    result.sort_by_key(Model::size);
    Ok(result)
}
