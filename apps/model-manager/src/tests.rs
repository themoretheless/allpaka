use crate::{
    catalog::{self, Model, Part},
    queue::{Command, Event, Queue, Status},
    storage::{self, Store},
    transfer::Hub,
};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    thread,
    time::{Duration, Instant},
};
use tempfile::tempdir;

pub(crate) const PAYLOAD: &[u8] = b"GGUF\x03\x00\x00\x00an example payload with a known digest";
pub(crate) fn sample() -> Model {
    Model {
        provider: Default::default(),
        title: "Small".into(),
        repository: "demo/Small-GGUF".into(),
        revision: "d".repeat(40),
        files: vec![Part {
            source: "Small-Q4_K_M.gguf".into(),
            size: PAYLOAD.len() as u64,
            sha256: format!("{:x}", Sha256::digest(PAYLOAD)),
        }],
    }
}

pub(crate) fn listener() -> (Hub, TcpListener) {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    (Hub::local(server.local_addr().unwrap()), server)
}
pub(crate) fn request(listener: &TcpListener) -> (TcpStream, String) {
    let (mut stream, _) = listener.accept().unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut input = BufReader::new(&mut stream);
    let mut header = String::new();
    while !header.ends_with("\r\n\r\n") {
        assert_ne!(input.read_line(&mut header).unwrap(), 0)
    }
    (stream, header.to_ascii_lowercase())
}
pub(crate) fn respond(mut stream: TcpStream, header: &str, bytes: &[u8]) {
    write!(
        stream,
        "HTTP/1.1 {header}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        bytes.len()
    )
    .unwrap();
    stream.write_all(bytes).unwrap();
}
fn wait(queue: &Queue, model: &Model, until: impl Fn(&Status) -> bool) -> u64 {
    let limit = Instant::now() + Duration::from_secs(12);
    loop {
        let result = queue
            .receive(limit.saturating_duration_since(Instant::now()))
            .expect("download did not reach expected state");
        if let Event::Status {
            id, status, bytes, ..
        } = result
        {
            if id == model.id() && until(&status) {
                return bytes;
            }
            if let Status::Failed(problem) = status {
                panic!("unexpected download error {problem}")
            }
        }
    }
}
pub(crate) fn assert_published(root: &Path, model: &Model) {
    for part in &model.files {
        assert_eq!(
            fs::read(root.join(model.id()).join(part.name())).unwrap(),
            PAYLOAD
        );
    }
}

#[test]
fn catalog_is_pinned_complete_and_searchable() {
    let models = catalog::bundled().unwrap();
    assert_eq!(models.len(), 31);
    assert_eq!(models.iter().filter(|m| m.files.len() > 1).count(), 2);
    assert_eq!(
        models
            .iter()
            .filter(|m| m.matches("Llama 3.2 q4_k_m"))
            .count(),
        1
    );
    assert!(models
        .iter()
        .filter(|m| m.provider.kind() != "ollama")
        .all(|m| m.quant() != "GGUF"));
    assert!(models.iter().any(|m| m.quant() == "UD-Q2_K_XL"));
    let mut m = sample();
    let old = m.id();
    m.title = "Small variant".to_string();
    assert_eq!(m.id(), old);
    m.revision = "e".repeat(40);
    assert_ne!(m.id(), old);
}

#[test]
fn repository_lookup_keeps_only_full_sets_of_text_model_shards() {
    let file = |name: &str| json!({"rfilename":name,"lfs":{"size":1000,"sha256":"b".repeat(64)}});
    let data = json!({"sha":"9".repeat(40),"siblings":[
        file("q/part-Q6_K-00002-of-00002.gguf"),file("q/part-Q6_K-00001-of-00002.gguf"),
        file("other-00001-of-00003.gguf"),file("mmproj-F16.gguf"),file("../foreign.gguf"),
        file("https://bad.host/hub.gguf"),file("file.md"),{"rfilename":"old.gguf"}
    ]});
    let models = catalog::from_hub("test/demo-GGUF", &serde_json::to_vec(&data).unwrap()).unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].files.len(), 2);
    assert_eq!(models[0].files[0].name(), "part-Q6_K-00001-of-00002.gguf");
    assert_eq!(models[0].quant(), "Q6_K");
    for value in [
        "../repo",
        "test/../repo",
        "https://example.org/test/repo",
        "user/repo?ref=abc",
        "a/b%2fc",
        "x:y/repo",
        "/invalid",
        "user/repo#fragment",
    ] {
        assert!(catalog::repository(value).is_none(), "{value}");
    }
    assert_eq!(
        catalog::repository("https://huggingface.co/owner/demo/"),
        Some("owner/demo")
    );
    for value in [
        "a/../../b.gguf",
        "x\\hello.gguf",
        "D:/secret.gguf",
        "%2e%2e/test.gguf",
        "AUX.gguf",
        "test-00002-of-00002.gguf",
        "some.exe",
    ] {
        let mut model = sample();
        model.files[0].source = value.into();
        assert!(model.validate().is_err(), "{value}");
    }
}

#[test]
fn interrupted_download_survives_restart_and_resumes_without_replacing_data() {
    let tmp = tempdir().unwrap();
    let model = sample();
    let (hub, server) = listener();
    let copy = model.clone();
    let handle = thread::spawn(move || {
        let (mut s, h) = request(&server);
        assert!(h.contains(&format!("/resolve/{}/small-q4_k_m.gguf", copy.revision)));
        write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            PAYLOAD.len()
        )
        .unwrap();
        s.write_all(&PAYLOAD[..12]).unwrap();
        drop(s);
        let (s, h) = request(&server);
        assert!(h.contains("range: bytes=12-"));
        respond(
            s,
            &format!(
                "206 Partial Content\r\nContent-Range: bytes 12-{}/{}",
                PAYLOAD.len() - 1,
                PAYLOAD.len()
            ),
            &PAYLOAD[12..],
        );
    });
    let start = |store| {
        let queue = Queue::new(store, hub.clone()).unwrap();
        assert!(queue.send(Command::Start(model.clone())));
        queue
    };
    let q = start(Store::open(tmp.path()).unwrap());
    assert_eq!(wait(&q, &model, |s| matches!(s, Status::Failed(_))), 12);
    assert!(!tmp.path().join(model.id()).exists());
    drop(q);
    let store = Store::open(tmp.path()).unwrap();
    let (mut restored, invalid) = store.scan().unwrap();
    assert_eq!(invalid, 0);
    let pending = restored.pop().unwrap();
    assert!(!pending.published);
    assert_eq!(pending.bytes, 12);
    let q = start(store);
    wait(&q, &model, |s| matches!(s, Status::Ready));
    for late_click in [
        Command::Cancel(model.clone()),
        Command::Start(model.clone()),
    ] {
        assert!(q.send(late_click));
        assert_eq!(
            wait(&q, &model, |s| matches!(s, Status::Ready)),
            model.size()
        );
    }
    assert_published(tmp.path(), &model);
    drop(q);
    handle.join().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    assert!(store.scan().unwrap().0[0].published);
    assert!(store.prepare(&model).is_err());
    assert!(store.discard(&model).is_err());
    assert_published(tmp.path(), &model);
}

#[test]
fn pause_does_not_wait_for_headers_and_the_next_download_can_finish() {
    let tmp = tempdir().unwrap();
    let model = sample();
    let mut other = model.clone();
    other.revision = "f".repeat(40);
    let (hub, server) = listener();
    let queue = Queue::new(Store::open(tmp.path()).unwrap(), hub).unwrap();
    queue.send(Command::Start(model.clone()));
    let (_slow, _) = request(&server);
    queue.send(Command::Start(other.clone()));
    wait(&queue, &other, |s| matches!(s, Status::Queued));
    queue.send(Command::Pause(model.id()));
    wait(&queue, &model, |s| matches!(s, Status::Paused));
    let (next, h) = request(&server);
    assert!(h.contains(&other.revision));
    respond(next, "200 OK", PAYLOAD);
    wait(&queue, &other, |s| matches!(s, Status::Ready));
    queue.send(Command::Cancel(model.clone()));
    wait(&queue, &model, |s| matches!(s, Status::Available));
    drop(queue);
    assert_published(tmp.path(), &other);
    assert_eq!(Store::open(tmp.path()).unwrap().scan().unwrap().0.len(), 1);
}

#[tokio::test]
async fn invalid_range_cannot_damage_a_prefix_and_ignored_range_restarts() {
    let tmp = tempdir().unwrap();
    let model = sample();
    let store = Store::open(tmp.path()).unwrap();
    let dir = store.prepare(&model).unwrap();
    let prefix = dir.join(model.files[0].name());
    fs::write(&prefix, &PAYLOAD[..7]).unwrap();
    let (hub, server) = listener();
    let handle = thread::spawn(move || {
        let (stream, h) = request(&server);
        assert!(h.contains("range: bytes=7-"));
        respond(
            stream,
            &format!(
                "206 Partial Content\r\nContent-Range: bytes 6-{}/{}",
                PAYLOAD.len() - 1,
                PAYLOAD.len()
            ),
            &PAYLOAD[6..],
        );
        let (stream, h) = request(&server);
        assert!(h.contains("range: bytes=7-"));
        respond(stream, "200 OK", PAYLOAD);
    });
    assert!(hub.download(&store, &model, |_| {}).await.is_err());
    assert_eq!(fs::read(&prefix).unwrap(), PAYLOAD[..7]);
    hub.download(&store, &model, |_| {}).await.unwrap();
    assert_published(tmp.path(), &model);
    handle.join().unwrap();
}

#[tokio::test]
async fn corrupt_shard_never_publishes_and_retry_preserves_good_parts() {
    let tmp = tempdir().unwrap();
    let mut model = sample();
    let mut part = model.files[0].clone();
    model.files[0].source = "q/test-00001-of-00002.gguf".into();
    part.source = "q/test-00002-of-00002.gguf".into();
    model.files.push(part);
    let store = Store::open(tmp.path()).unwrap();
    let (hub, server) = listener();
    let handle = thread::spawn(move || {
        for index in [1, 2] {
            let (stream, h) = request(&server);
            assert!(h.contains(&format!("test-{index:05}-of-00002.gguf")));
            let mut content = PAYLOAD.to_owned();
            if index == 2 {
                content[18] = 0;
            }
            respond(stream, "200 OK", &content);
        }
        let (stream, h) = request(&server);
        assert!(h.contains("test-00002-of-00002.gguf"));
        respond(stream, "200 OK", PAYLOAD);
    });
    assert!(hub
        .download(&store, &model, |_| {})
        .await
        .unwrap_err()
        .to_string()
        .contains("SHA-256"));
    assert!(!tmp.path().join(model.id()).exists());
    assert_eq!(store.pending_bytes(&model).unwrap(), PAYLOAD.len() as u64);
    hub.download(&store, &model, |_| {}).await.unwrap();
    assert_published(tmp.path(), &model);
    handle.join().unwrap();
}

#[test]
fn directory_lock_and_collision_protection() {
    let tmp = tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    assert!(Store::open(tmp.path()).is_err());
    let model = sample();
    let pending = store.prepare(&model).unwrap();
    let outside = pending.join("user-file");
    fs::write(&outside, b"keep").unwrap();
    fs::write(pending.join(model.files[0].name()), PAYLOAD).unwrap();
    assert!(store.publish(&model).is_err());
    assert!(store.discard(&model).is_err());
    assert_eq!(fs::read(outside).unwrap(), b"keep");
    let dest = tmp.path().join(model.id());
    fs::create_dir(&dest).unwrap();
    assert!(store.prepare(&model).is_err());
    assert!(store.publish(&model).is_err());
}

#[test]
fn conflicting_destination_does_not_trap_a_job_or_destroy_user_files() {
    let tmp = tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let model = sample();
    let pending = store.prepare(&model).unwrap();
    fs::write(pending.join(model.files[0].name()), PAYLOAD).unwrap();
    let dest = tmp.path().join(model.id());
    fs::create_dir(&dest).unwrap();
    let keep = dest.join("user-file");
    fs::write(&keep, b"keep").unwrap();
    assert!(store.publish(&model).is_err());
    store.discard(&model).unwrap();
    assert!(!pending.exists());
    assert_eq!(fs::read(keep).unwrap(), b"keep");
    assert!(!store.published(&model));
}

#[test]
fn stale_partial_copy_cannot_hide_a_published_model_on_restart() {
    let tmp = tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let model = sample();
    let pending = store.prepare(&model).unwrap();
    fs::write(pending.join(model.files[0].name()), PAYLOAD).unwrap();
    store.publish(&model).unwrap();
    fs::create_dir(&pending).unwrap();
    fs::copy(
        tmp.path().join(model.id()).join("allpaka.json"),
        pending.join("allpaka.json"),
    )
    .unwrap();
    let (saved, invalid) = store.scan().unwrap();
    assert_eq!((saved.len(), invalid), (1, 1));
    assert!(saved[0].published);
    assert_eq!(saved[0].bytes, model.size());
}

#[cfg(unix)]
#[test]
fn symlink_and_hard_link_cannot_redirect_writes() {
    let tmp = tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let model = sample();
    let pending = store.prepare(&model).unwrap();
    let target = tmp.path().join("real");
    let file = pending.join(model.files[0].name());
    fs::write(&target, b"abcd").unwrap();
    std::os::unix::fs::symlink(&target, &file).unwrap();
    assert!(storage::append(&pending, &model.files[0], 4).is_err());
    assert!(store.discard(&model).is_err());
    fs::remove_file(&file).unwrap();
    fs::hard_link(&target, &file).unwrap();
    assert!(storage::append(&pending, &model.files[0], 4).is_err());
    assert!(store.discard(&model).is_err());
    assert_eq!(fs::read(target).unwrap(), b"abcd");
}

#[tokio::test]
#[ignore = "downloads a 270 MiB public GGUF into a temporary directory"]
async fn real_hub_gguf() {
    let tmp = tempdir().unwrap();
    let model = catalog::bundled()
        .unwrap()
        .into_iter()
        .min_by_key(Model::size)
        .unwrap();
    let hub = Hub::new().unwrap();
    let repo = hub.lookup(&model.repository).await.unwrap();
    assert!(repo.iter().any(|m| m.files == model.files));
    let store = Store::open(tmp.path()).unwrap();
    hub.download(&store, &model, |_| {}).await.unwrap();
    let path = store.root().join(model.id()).join(model.files[0].name());
    assert_eq!(path.metadata().unwrap().len(), model.size());
    println!(
        "{} {} B {}",
        model.title,
        model.size(),
        model.files[0].sha256
    );
    if let Some(bin) = std::env::var_os("ALLPAKA_INSPECT_BIN") {
        assert!(std::process::Command::new(bin)
            .arg("inspect")
            .arg(path)
            .status()
            .unwrap()
            .success());
    }
}
