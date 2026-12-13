//! Explicit repository selection and immutable artifact URLs. Network callers
//! can only name HTTPS indexes the user registered on the command line.
use crate::catalog::{self, safe_segment, Model, Part, Provider};
use anyhow::{bail, ensure, Context, Result};
use reqwest::Url;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub const SCOPE: &str = "https://modelscope.cn";
pub const OLLAMA: &str = "https://registry.ollama.ai";

#[derive(Clone, Debug, Default)]
pub struct Indexes(BTreeMap<String, Url>);

impl Indexes {
    pub fn parse(specs: &[String]) -> Result<Self> {
        let mut indexes = BTreeMap::new();
        for spec in specs {
            let (name, link) = spec
                .split_once('=')
                .context("Ожидается имя=https://сервер/каталог.json")?;
            let url = Url::parse(link).context("Неверный адрес каталога")?;
            ensure!(
                safe_segment(name)
                    && name.len() <= 32
                    && !matches!(name, "hf" | "ms" | "https" | "ollama")
                    && url.scheme() == "https"
                    && url.has_host()
                    && url.username().is_empty()
                    && url.password().is_none()
                    && url.query().is_none()
                    && url.fragment().is_none()
                    && !url.path().ends_with('/'),
                "Нужен именованный HTTPS-каталог без пароля и параметров"
            );
            ensure!(
                indexes.insert(name.to_owned(), url).is_none(),
                "Повтор имени каталога"
            );
        }
        Ok(Self(indexes))
    }
    pub fn names(&self) -> Vec<String> {
        self.0.keys().cloned().collect()
    }
    pub fn keys(&self) -> Result<BTreeMap<String, String>> {
        self.0
            .keys()
            .map(|name| Ok((name.clone(), self.hash(name)?)))
            .collect()
    }
    pub fn index(&self, name: &str) -> Result<&Url> {
        self.0
            .get(name)
            .context("Укажите каталог через --repository")
    }
    fn hash(&self, name: &str) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(self.index(name)?.as_str().as_bytes())
        ))
    }
    pub fn parse_index(&self, name: &str, bytes: &[u8]) -> Result<Vec<Model>> {
        let mut models: Vec<Model> =
            serde_json::from_slice(bytes).context("Ожидается массив моделей GGUF")?;
        ensure!(
            !models.is_empty() && models.len() <= 4096,
            "Пустой или слишком большой каталог"
        );
        let provider = Provider::Https {
            alias: name.into(),
            index_key: self.hash(name)?,
        };
        for model in &mut models {
            model.provider = provider.clone();
            model.validate()?;
        }
        Ok(models)
    }
    pub fn download(&self, hf: &str, model: &Model, part: &Part) -> Result<String> {
        let repo = &model.repository;
        let rev = &model.revision;
        match &model.provider {
            Provider::HuggingFace => Ok(format!("{hf}/{repo}/resolve/{rev}/{}", part.source)),
            Provider::ModelScope => {
                let mut url = Url::parse(&format!("{SCOPE}/api/v1/models/{repo}/repo"))?;
                url.query_pairs_mut()
                    .append_pair("Revision", rev)
                    .append_pair("FilePath", &part.source);
                Ok(url.into())
            }
            Provider::Ollama { .. } => {
                Ok(format!("{OLLAMA}/v2/{repo}/blobs/sha256:{}", part.sha256))
            }
            Provider::Https { alias, index_key } => {
                ensure!(&self.hash(alias)? == index_key, "Адрес каталога изменился");
                Ok(self.index(alias)?.join(&part.source)?.into())
            }
            Provider::Local { .. } => bail!("Файл уже на диске"),
            Provider::Server { .. } => bail!("Сервер не сообщает источник файла"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Query {
    HuggingFace(String),
    ModelScope(String),
    Ollama(String, String),
    Index(String),
}
impl Query {
    pub fn parse(text: &str, default: &str) -> Option<Self> {
        let text = text.trim().trim_end_matches('/');
        let mut source = default;
        let mut value = text;
        for (prefix, kind) in [
            ("https://huggingface.co/", "hf"),
            ("hf:", "hf"),
            ("https://modelscope.cn/models/", "ms"),
            ("https://www.modelscope.cn/models/", "ms"),
            ("ms:", "ms"),
            ("https://ollama.com/", "ollama"),
            ("ollama:", "ollama"),
            ("https:", "https"),
        ] {
            if let Some(rest) = text.strip_prefix(prefix) {
                source = kind;
                value = rest;
                break;
            }
        }
        match source {
            "hf" => Some(Self::HuggingFace(catalog::repository(value)?.to_owned())),
            "ms" => Some(Self::ModelScope(catalog::repository(value)?.to_owned())),
            "ollama" => {
                let (repo, tag) = value.rsplit_once(':').unwrap_or((value, "latest"));
                let repo = if safe_segment(repo) {
                    format!("library/{repo}")
                } else {
                    catalog::repository(repo)?.to_string()
                };
                (safe_segment(tag) && repo.bytes().all(|b| !b.is_ascii_uppercase()))
                    .then(|| Self::Ollama(repo, tag.into()))
            }
            "https" if safe_segment(value) => Some(Self::Index(value.into())),
            _ => None,
        }
    }
    pub fn canonical(&self) -> String {
        match self {
            Self::HuggingFace(repo) => format!("hf:{repo}"),
            Self::ModelScope(repo) => format!("ms:{repo}"),
            Self::Ollama(repo, tag) => format!("ollama:{repo}:{tag}"),
            Self::Index(name) => format!("https:{name}"),
        }
    }
}

pub fn homepage(model: &Model) -> Option<String> {
    let repo = &model.repository;
    match &model.provider {
        Provider::HuggingFace => Some(format!(
            "https://huggingface.co/{repo}/tree/{}",
            model.revision
        )),
        Provider::ModelScope => Some(format!("{SCOPE}/models/{repo}")),
        Provider::Ollama { tag } => Some(format!("https://ollama.com/{repo}:{tag}")),
        _ => None,
    }
}

pub fn latest(bytes: &[u8]) -> Result<String> {
    let meta: Value = serde_json::from_slice(bytes)?;
    let branches = meta["Data"]["RevisionMap"]["Branches"]
        .as_array()
        .context("Нет веток ModelScope")?;
    let head = branches
        .iter()
        .find(|v| v["Revision"] == "master")
        .or_else(|| branches.iter().find(|v| v["Revision"] == "main"))
        .context("Ветка ModelScope не найдена")?;
    let rev = head["Sha"].as_str().context("Нет ревизии ModelScope")?;
    ensure!(
        rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()),
        "Неверная ревизия ModelScope"
    );
    Ok(rev.into())
}

pub fn scope(repo: &str, rev: &str, bytes: &[u8]) -> Result<Vec<Model>> {
    let meta: Value = serde_json::from_slice(bytes)?;
    let files = meta["Data"]["Files"]
        .as_array()
        .context("Нет списка файлов ModelScope")?;
    ensure!(files.len() <= 4096, "Слишком много файлов");
    let parts = files.iter().filter_map(|v| {
        Some(Part {
            source: v["Path"].as_str()?.to_owned(),
            size: v["Size"].as_u64()?,
            sha256: v["Sha256"].as_str()?.to_ascii_lowercase(),
        })
    });
    catalog::group_parts(Provider::ModelScope, repo, rev, parts)
}

pub fn ollama(repo: &str, tag: &str, bytes: &[u8]) -> Result<Vec<Model>> {
    let meta: Value = serde_json::from_slice(bytes)?;
    ensure!(
        meta["schemaVersion"] == 2,
        "Неизвестная версия манифеста Ollama"
    );
    let layers = meta["layers"].as_array().context("Нет слоёв Ollama")?;
    ensure!(
        !layers
            .iter()
            .any(|l| l["mediaType"] == "application/vnd.ollama.image.adapter"),
        "Модель требует отдельный адаптер"
    );
    let mut weights = layers
        .iter()
        .filter(|l| l["mediaType"] == "application/vnd.ollama.image.model");
    let layer = weights.next().context("Нет весов модели в Ollama")?;
    ensure!(weights.next().is_none(), "У модели несколько слоёв весов");
    let hash = layer["digest"]
        .as_str()
        .and_then(|s| s.strip_prefix("sha256:"))
        .context("Нет SHA-256 в Ollama")?;
    let name = repo.rsplit('/').next().context("Неверное имя Ollama")?;
    let model = Model {
        provider: Provider::Ollama { tag: tag.into() },
        repository: repo.into(),
        title: format!("{name}:{tag}"),
        revision: hash.into(),
        files: vec![Part {
            source: format!("{name}-{tag}.gguf"),
            size: layer["size"].as_u64().context("Нет размера модели")?,
            sha256: hash.into(),
        }],
    };
    model.validate()?;
    Ok(vec![model])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn sources_are_explicit_and_never_accept_arbitrary_links() {
        for (query, source, canonical) in [
            ("m/demo", "hf", "hf:m/demo"),
            ("https://huggingface.co/user/demo/", "ms", "hf:user/demo"),
            ("https://modelscope.cn/models/x/y", "hf", "ms:x/y"),
            ("qwen2.5:0.5b", "ollama", "ollama:library/qwen2.5:0.5b"),
            (
                "https://ollama.com/library/m",
                "hf",
                "ollama:library/m:latest",
            ),
            ("myteam", "https", "https:myteam"),
        ] {
            assert_eq!(Query::parse(query, source).unwrap().canonical(), canonical)
        }
        for input in [
            "ollama:../trusted",
            "ms://example.org",
            "https://example.org/index.json",
            "https:../x",
            "hf:a/%2e%2e",
            "ollama:x:../a",
            "ollama:user/repo:x?a=b",
        ] {
            assert!(Query::parse(input, "hf").is_none(), "{input}");
        }
        for spec in [
            "unset",
            "a=http://example.org/index",
            "s=file:///tmp/a",
            "a=https://x:y@example.org/file.json",
            "../a=https://example.org/index",
            "a=https://example.org/index?secret=1",
            "ollama=https://example.org/index",
        ] {
            assert!(Indexes::parse(&[spec.into()]).is_err(), "{spec}")
        }
    }

    #[test]
    fn modelscope_and_ollama_are_pinned_to_the_correct_file() {
        let rev = "a".repeat(40);
        let previous = "9".repeat(40);
        let hash = "f".repeat(64);
        let branches = json!({"Data":{"RevisionMap":{"Branches":[{"Revision":"other","Sha":previous},{"Revision":"master","Sha":rev}]}}});
        assert_eq!(latest(branches.to_string().as_bytes()).unwrap(), rev);
        let data = json!({"Data":{"Files":[{"Path":"q/a-Q8_0.gguf","Size":30,"Sha256":hash,"Revision":previous},{"Path":"not.weights","Size":30}]}});
        let list = scope("org/model", &rev, data.to_string().as_bytes()).unwrap();
        let url = Indexes::default()
            .download("", &list[0], &list[0].files[0])
            .unwrap();
        assert_eq!(
            url,
            format!("{SCOPE}/api/v1/models/org/model/repo?Revision={rev}&FilePath=q%2Fa-Q8_0.gguf")
        );
        let layer = json!({"mediaType":"application/vnd.ollama.image.model","size":30,"digest":format!("sha256:{hash}")});
        let mut manifest = json!({"schemaVersion":2,"layers":[{"mediaType":"application/vnd.ollama.image.template"},layer]});
        let o = ollama("library/demo", "tiny", manifest.to_string().as_bytes()).unwrap();
        let url = Indexes::default()
            .download("", &o[0], &o[0].files[0])
            .unwrap();
        assert_eq!(url, format!("{OLLAMA}/v2/library/demo/blobs/sha256:{hash}"));
        manifest["layers"].as_array_mut().unwrap().push(layer);
        assert!(ollama("library/demo", "tiny", manifest.to_string().as_bytes()).is_err());
        let mut other = list[0].clone();
        other.provider = Provider::HuggingFace;
        assert_ne!(other.id(), list[0].id());
    }
}
