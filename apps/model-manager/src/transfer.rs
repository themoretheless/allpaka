//! HTTP and hashing run on a dedicated worker. Dropping a transfer at any await
//! point leaves a resumable prefix or a completely published model.
use crate::catalog::{self, Model, Part};
use crate::sources::{self, Indexes, Query, OLLAMA, SCOPE};
use crate::storage::{self, Store};
use anyhow::{bail, ensure, Context, Result};
use reqwest::{header, Client, Response, StatusCode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::task::yield_now;

const HUB: &str = "https://huggingface.co";
const METADATA_LIMIT: usize = 4 * 1024 * 1024;
const BUFFER: usize = 1024 * 1024;

#[derive(Clone)]
pub struct Hub {
    origin: String,
    client: Client,
    pub indexes: Indexes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Connecting,
    Downloading,
    Verifying,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Progress {
    pub phase: Phase,
    pub bytes: u64,
    pub rate: u64,
    pub part: usize,
}

fn network_error(err: reqwest::Error) -> anyhow::Error {
    let message = if err.is_timeout() {
        "Истекло время ожидания. Повторите загрузку"
    } else if err.is_connect() {
        "Нет соединения. Проверьте сеть"
    } else {
        "Соединение прервалось. Повторите загрузку"
    };
    anyhow::Error::new(err.without_url()).context(message)
}

fn status_error(code: StatusCode) -> anyhow::Error {
    let message = match code.as_u16() {
        401 | 403 => "Нет доступа к репозиторию",
        404 => "Модель или файл не найдены",
        429 => "Слишком много запросов. Повторите позже",
        _ => "Ошибка сервера",
    };
    anyhow::anyhow!("{message} (HTTP {})", code.as_u16())
}

// A server may ignore Range and return the whole file. In that case reset the
// local prefix only *after* validating the response. Never append to a 200.
fn response_offset(response: &Response, requested: u64, size: u64) -> Result<u64> {
    let headers = response.headers();
    if let Some(encoding) = headers.get(header::CONTENT_ENCODING) {
        ensure!(
            encoding.as_bytes().eq_ignore_ascii_case(b"identity"),
            "Сервер изменил кодирование файла"
        );
    }
    let start = match response.status() {
        StatusCode::PARTIAL_CONTENT => {
            let expected = format!("bytes {requested}-{}/{size}", size - 1);
            ensure!(
                headers
                    .get(header::CONTENT_RANGE)
                    .is_some_and(|v| v == expected.as_str()),
                "Неверный диапазон данных от сервера"
            );
            requested
        }
        StatusCode::OK => {
            ensure!(
                headers.get(header::CONTENT_RANGE).is_none(),
                "Противоречивые заголовки ответа"
            );
            0
        }
        code => return Err(status_error(code)),
    };
    if let Some(length) = response.content_length() {
        ensure!(length == size - start, "Сервер сообщил другой размер файла");
    }
    Ok(start)
}

impl Hub {
    pub fn new() -> Result<Self> {
        let client = Client::builder()
            .https_only(true)
            .connect_timeout(Duration::from_secs(20))
            .read_timeout(Duration::from_secs(45))
            .user_agent(concat!("allpaka-model-manager/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self {
            origin: HUB.to_owned(),
            indexes: Indexes::default(),
            client,
        })
    }

    #[cfg(test)]
    pub fn local(addr: std::net::SocketAddr) -> Self {
        assert!(addr.ip().is_loopback());
        Self {
            origin: format!("http://{addr}"),
            indexes: Indexes::default(),
            client: Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(8))
                .build()
                .unwrap(),
        }
    }

    pub async fn lookup(&self, query: &str) -> Result<Vec<Model>> {
        match Query::parse(query, "hf").context("Проверьте адрес репозитория")?
        {
            Query::HuggingFace(repo) => {
                let url = format!("{}/api/models/{repo}", self.origin);
                let bytes = self
                    .metadata(self.client.get(url).query(&[("blobs", "true")]))
                    .await?;
                catalog::from_hub(&repo, &bytes)
            }
            Query::ModelScope(repo) => {
                let api = format!("{SCOPE}/api/v1/models/{repo}");
                let revision = sources::latest(
                    &self
                        .metadata(self.client.get(format!("{api}/revisions")))
                        .await?,
                )?;
                let bytes = self
                    .metadata(
                        self.client
                            .get(format!("{api}/repo/files"))
                            .query(&[("Revision", revision.as_str()), ("Recursive", "true")]),
                    )
                    .await?;
                sources::scope(&repo, &revision, &bytes)
            }
            Query::Ollama(repo, tag) => {
                let url = format!("{OLLAMA}/v2/{repo}/manifests/{tag}");
                let bytes = self
                    .metadata(self.client.get(url).header(
                        header::ACCEPT,
                        "application/vnd.docker.distribution.manifest.v2+json",
                    ))
                    .await?;
                sources::ollama(&repo, &tag, &bytes)
            }
            Query::Index(alias) => {
                let bytes = self
                    .metadata(self.client.get(self.indexes.index(&alias)?.clone()))
                    .await?;
                self.indexes.parse_index(&alias, &bytes)
            }
        }
    }

    async fn metadata(&self, request: reqwest::RequestBuilder) -> Result<Vec<u8>> {
        let mut response = request
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(network_error)?;
        if response.status() != StatusCode::OK {
            return Err(status_error(response.status()));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(network_error)? {
            ensure!(
                bytes.len() + chunk.len() <= METADATA_LIMIT,
                "Ответ каталога слишком большой"
            );
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    }

    async fn fetch(
        &self,
        model: &Model,
        dir: &Path,
        part: &Part,
        progress: &mut impl FnMut(u64, u64),
    ) -> Result<()> {
        let offset = storage::part_size(dir, part)?;
        if offset == part.size {
            return Ok(());
        }
        let url = self.indexes.download(&self.origin, model, part)?;
        let mut request = self
            .client
            .get(url)
            .header(header::ACCEPT_ENCODING, "identity");
        if offset > 0 {
            request = request.header(header::RANGE, format!("bytes={offset}-"));
        }
        let mut response = request.send().await.map_err(network_error)?;
        let start = response_offset(&response, offset, part.size)?;
        let file = storage::append(dir, part, offset)?;
        if start < offset {
            file.set_len(0)?;
        }
        let mut file = BufWriter::with_capacity(BUFFER, file);
        let mut received = start;
        let mut last = (Instant::now(), start);
        let mut rate = 0;
        progress(start, rate);
        while let Some(chunk) = response.chunk().await.map_err(network_error)? {
            ensure!(
                chunk.len() as u64 <= part.size - received,
                "Сервер прислал лишние данные"
            );
            file.write_all(&chunk)
                .context("Не удалось записать файл на диск")?;
            received += chunk.len() as u64;
            let elapsed = last.0.elapsed();
            if elapsed >= Duration::from_millis(200) {
                let current = ((received - last.1) as f64 / elapsed.as_secs_f64()) as u64;
                rate = if rate == 0 {
                    current
                } else {
                    (3 * rate + current) / 4
                };
                progress(received, rate);
                last = (Instant::now(), received);
            }
        }
        file.flush()?;
        file.get_ref().sync_data()?;
        ensure!(
            received == part.size,
            "Получена только часть файла. Можно продолжить"
        );
        Ok(())
    }

    pub async fn download(
        &self,
        store: &Store,
        model: &Model,
        mut report: impl FnMut(Progress),
    ) -> Result<()> {
        let dir = store.prepare(model)?;
        let mut bytes = storage::bytes(&dir, model)?;
        if let Some(free) = store.available() {
            ensure!(free >= model.size() - bytes, "Недостаточно места на диске");
        }
        for (i, part) in model.files.iter().enumerate() {
            report(Progress {
                phase: Phase::Connecting,
                bytes,
                rate: 0,
                part: i + 1,
            });
            let others = bytes - storage::part_size(&dir, part)?;
            self.fetch(model, &dir, part, &mut |n, rate| {
                report(Progress {
                    phase: Phase::Downloading,
                    bytes: others + n,
                    rate,
                    part: i + 1,
                });
            })
            .await?;
            bytes = others + part.size;
        }
        // Verify bytes read back from disk, including every resumed prefix.
        let mut checked = 0;
        let mut buffer = vec![0; BUFFER];
        for (i, part) in model.files.iter().enumerate() {
            let mut hash = Sha256::new();
            let mut file = storage::read_part(&dir, part)?;
            let mut magic = [0; 4];
            file.read_exact(&mut magic)?;
            hash.update(magic);
            let mut last = Instant::now();
            report(Progress {
                phase: Phase::Verifying,
                bytes: checked,
                rate: 0,
                part: i + 1,
            });
            checked += magic.len() as u64;
            loop {
                let n = file.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                hash.update(&buffer[..n]);
                checked += n as u64;
                if last.elapsed() >= Duration::from_millis(200) {
                    report(Progress {
                        phase: Phase::Verifying,
                        bytes: checked,
                        rate: 0,
                        part: i + 1,
                    });
                    last = Instant::now();
                }
                yield_now().await;
            }
            drop(file);
            if magic != *b"GGUF"
                || !part
                    .sha256
                    .eq_ignore_ascii_case(&format!("{:x}", hash.finalize()))
            {
                // Only this corrupt staging part is invalid. Keep other shards.
                std::fs::remove_file(dir.join(part.name()))?;
                bail!("Часть {} не прошла проверку GGUF и SHA-256", i + 1);
            }
        }
        store.publish(model)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{assert_published, sample, PAYLOAD};
    use std::{io::BufRead, net::TcpListener, sync::Arc};
    use tempfile::tempdir;

    #[tokio::test]
    async fn registered_index_uses_tls_for_manifest_and_validated_relative_parts() {
        let cert = rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).unwrap();
        let root = reqwest::Certificate::from_der(cert.cert.der()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        #[expect(
            deprecated,
            reason = "use the same ring provider as reqwest for this isolated loopback fixture"
        )]
        let config = rustls::ServerConfig::builder_with_provider(Arc::new(
            rustls::crypto::ring::default_provider(),
        ))
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![cert.cert.der().clone()],
            rustls::pki_types::PrivatePkcs8KeyDer::from(cert.key_pair.serialize_der()).into(),
        )
        .unwrap();
        let config = Arc::new(config);
        let server = std::thread::spawn(move || {
            let mut model = sample();
            model.files[0].source = "weights/demo-Q4_K_M.gguf".into();
            let manifest = serde_json::to_vec(&[model]).unwrap();
            for (path, body) in [
                ("/public/index.json", manifest.as_slice()),
                ("/public/weights/demo-Q4_K_M.gguf", PAYLOAD),
            ] {
                let (socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let tls = rustls::ServerConnection::new(config.clone()).unwrap();
                let mut channel = rustls::StreamOwned::new(tls, socket);
                {
                    let mut reader = std::io::BufReader::new(&mut channel);
                    let mut headers = String::new();
                    while !headers.ends_with("\r\n\r\n") {
                        assert!(reader.read_line(&mut headers).unwrap() > 0)
                    }
                    assert!(headers.starts_with(&format!("GET {path} HTTP/1.1")));
                    assert!(!headers.to_ascii_lowercase().contains("authorization:"));
                }
                write!(
                    channel,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                channel.write_all(body).unwrap();
                channel.flush().unwrap();
                channel.conn.send_close_notify();
            }
        });
        let mut hub = Hub::new().unwrap();
        hub.client = Client::builder()
            .no_proxy()
            .https_only(true)
            .add_root_certificate(root)
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap();
        hub.indexes = Indexes::parse(&[format!("lab=https://{addr}/public/index.json")]).unwrap();
        let models = hub.lookup("https:lab").await.unwrap();
        let model = &models[0];
        assert_eq!(model.provider.name(), "lab");
        let tmp = tempdir().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        hub.download(&store, model, |_| {}).await.unwrap();
        assert_published(tmp.path(), model);
        server.join().unwrap();
        let other = Indexes::parse(&["lab=https://example.org/other.json".into()]).unwrap();
        assert!(other.download(HUB, model, &model.files[0]).is_err());
    }
}
