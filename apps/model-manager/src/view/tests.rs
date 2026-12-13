use super::*;
use crate::transfer::Progress;
use std::fs::File;
use tempfile::tempdir;
fn index(form: &mut Downloads, key: &str, n: usize) -> usize {
    let r = form.runtime().unwrap();
    (0..r.control_count())
        .filter(|i| r.control_key(*i).ends_with(key))
        .nth(n)
        .unwrap_or_else(|| panic!("no {key} {n}"))
}
fn click(form: &mut Downloads, key: &str) {
    let i = index(form, key, 0);
    form.update(|r| r.activate_control(i)).unwrap();
}
fn shot(form: &mut Downloads, name: &str) {
    let r = form.runtime().unwrap();
    let width = r.width() as u32;
    let height = r.height() as u32;
    let pixels = r.pixels(width, height, 1.);
    assert_eq!(pixels.len(), width as usize * height as usize * 4);
    if let Some(path) = std::env::var_os("ALLPAKA_UI_SNAPSHOT_DIR") {
        let dir = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&dir).unwrap();
        let mut enc = png::Encoder::new(
            File::create(dir.join(format!("{name}.png"))).unwrap(),
            width,
            height,
        );
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()
            .unwrap()
            .write_image_data(&pixels)
            .unwrap();
        let a11y = r.accessibility_tree();
        serde_json::to_writer_pretty(
            File::create(dir.join(format!("{name}-tree.json"))).unwrap(),
            &a11y,
        )
        .unwrap();
        let controls: Vec<_> = (0..r.control_count())
            .map(|i| {
                (
                    r.control_key(i),
                    r.control_label(i),
                    r.control_bounds(i),
                    r.control_interactive(i),
                )
            })
            .collect();
        serde_json::to_writer_pretty(
            File::create(dir.join(format!("{name}-bounds.json"))).unwrap(),
            &controls,
        )
        .unwrap();
    }
}

#[test]
fn controls_search_switch_tabs_and_select_by_key() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    shot(&mut form, "catalog");
    click(&mut form, "theme");
    assert!(vm.light.get());
    shot(&mut form, "light");
    click(&mut form, "theme");
    let i = index(&mut form, "choice", 1);
    form.update(|r| r.activate_control(i)).unwrap();
    assert_eq!(vm.title.get(), "Gemma 3 270M IT");
    let search = index(&mut form, "search", 0);
    form.update(|r| {
        assert!(r.focus_control(search));
        r.text_insert("qwen3 8B");
    })
    .unwrap();
    shot(&mut form, "filtered");
    assert_eq!(vm.items.get().len(), 1);
    assert_eq!(vm.title.get(), "Qwen3 8B");
    click(&mut form, "clear");
    assert_eq!(vm.items.get().len(), 29);
    click(&mut form, "queue");
    shot(&mut form, "empty");
    assert_eq!(vm.tab.get(), "queue");
    assert!(vm.items.get().is_empty());
    click(&mut form, "goCatalog");
    assert_eq!(vm.tab.get(), "catalog");
    click(&mut form, "library");
    assert_eq!(vm.tab.get(), "library");
}

#[test]
fn detail_states_have_consistent_actions() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    let total = vm.entries.borrow()[0].model.size();
    let p = Progress {
        phase: Phase::Downloading,
        bytes: total * 43 / 100,
        rate: 33554432,
        part: 1,
    };
    for (state, name) in [
        (Status::Busy(p), "downloading"),
        (
            Status::Busy(Progress {
                phase: Phase::Verifying,
                rate: 0,
                ..p
            }),
            "checking",
        ),
        (Status::Queued, "queued"),
        (Status::Paused, "paused"),
        (
            Status::Failed("Соединение прервалось. Повторите загрузку".into()),
            "error",
        ),
        (Status::Ready, "ready"),
    ] {
        let has_task = state.in_queue();
        vm.entries.borrow_mut()[0].status = state;
        vm.entries.borrow_mut()[0].bytes = p.bytes;
        vm.tab
            .set(if has_task { "queue" } else { "library" }.into());
        for (width, height) in [(992, 688), (800, 540), (900, 628), (1440, 900)] {
            vm.resize(width, height);
            shot(&mut form, &format!("{name}-{width}"));
            let r = form.runtime().unwrap();
            assert_eq!(r.render_width(), width as f32);
            assert_eq!(r.render_height(), height as f32);
            assert_eq!(vm.can_cancel.get(), has_task);
            let bounds = |key: &str| -> [f32; 4] {
                let i = (0..r.control_count())
                    .find(|i| r.control_key(*i) == key)
                    .unwrap();
                r.control_bounds(i).try_into().unwrap()
            };
            let [x, y, w, h] = bounds("mainAction");
            let [sx, sy, sw, sh] = bounds(if has_task { "cancel" } else { "copyPath" });
            let footer_y = bounds("folderButton")[1];
            assert_eq!(x + w, sx + sw);
            if has_task {
                assert_eq!(x, sx);
            } else {
                let [px, py, pw, ph] = bounds("probe");
                assert!(px + pw <= sx && py == sy && ph == sh);
            }
            assert!(
                y + h <= sy && sy + sh <= footer_y - 16.,
                "{name} at {width}×{height}"
            );
            assert!(x + w <= width as f32 && h >= 32. && sh >= 32.);
            if height >= 628 {
                let [_, top, _, bh] = bounds("origin");
                assert!(
                    top + bh <= bounds("statusLine")[1],
                    "{name} at {width}×{height}"
                );
            }
        }
    }
}

#[test]
fn pointer_keyboard_scroll_and_filter_preserve_the_chosen_model() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    let first = index(&mut form, "choice", 0);
    let second = index(&mut form, "choice", 1);
    let last = index(&mut form, "choice", 28);
    form.update(|r| {
        let [x, y, w, h]: [f32; 4] = r.control_bounds(second).try_into().unwrap();
        let (a, b) = (x + w * 0.75, y + h * 0.5);
        assert_eq!(r.hit_index(a, b), second as i32);
        r.pointer(a, b, 1);
        r.pointer(a, b, 2);
    })
    .unwrap();
    assert_eq!(vm.title.get(), "Gemma 3 270M IT");
    form.update(|r| {
        let top = r.control_bounds(first)[1];
        r.pointer(80., top + 20., 0);
        r.scroll(0., 256.);
        assert!(
            r.control_bounds(first)[1] < top,
            "scrolling needs to move the rows"
        );
        assert!(r.focus_control(last));
        r.key_event(2, true, false);
        r.key_event(2, false, false);
    })
    .unwrap();
    assert!(vm.selected_model().unwrap().title.contains("235B"));
    let r = form.runtime().unwrap();
    assert!(r.control_bounds(last)[1] < r.height() - 72.);
    shot(&mut form, "scrolled");
    click(&mut form, "theme");
    assert!(vm.selected_model().unwrap().title.contains("235B"));
}

#[test]
fn clicking_download_pause_resume_and_cancel_updates_the_real_queue() {
    use crate::tests::{assert_published, listener, request, respond, sample, PAYLOAD};
    use std::{sync::mpsc, time::Duration};
    let tmp = tempdir().unwrap();
    let (hub, server) = listener();
    let model = sample();
    let (tx, rx) = mpsc::channel();
    let vm = DownloadsVm::new(
        Store::open(tmp.path()).unwrap(),
        hub,
        vec![model.clone()],
        move || {
            let _ = tx.send(());
        },
    )
    .unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    let wait_for = |form: &mut Downloads, expected: &str| {
        for _ in 0..30 {
            vm.poll();
            form.sync().unwrap();
            if vm.action.get() == expected {
                return;
            }
            rx.recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|_| panic!("expected {expected}, got {}", vm.action.get()));
        }
        panic!("did not reach {expected}")
    };
    click(&mut form, "mainAction");
    wait_for(&mut form, "Пауза");
    let (_stalled, _) = request(&server);
    click(&mut form, "queue");
    assert_eq!(vm.items.get().len(), 1);
    click(&mut form, "mainAction");
    wait_for(&mut form, "Продолжить");
    click(&mut form, "cancel");
    assert!(vm.confirm.borrow().is_some());
    vm.dismiss();
    assert!(vm.confirm.borrow().is_none());
    click(&mut form, "cancel");
    click(&mut form, "cancel");
    for _ in 0..5 {
        vm.poll();
        if vm.items.get().is_empty() {
            break;
        }
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    assert!(vm.items.get().is_empty());
    form.sync().unwrap();
    click(&mut form, "goCatalog");
    click(&mut form, "mainAction");
    wait_for(&mut form, "Пауза");
    let (_stalled, _) = request(&server);
    click(&mut form, "mainAction");
    wait_for(&mut form, "Продолжить");
    click(&mut form, "mainAction");
    wait_for(&mut form, "Пауза");
    let (s, _) = request(&server);
    respond(s, "200 OK", PAYLOAD);
    wait_for(&mut form, "Копировать команду запуска");
    click(&mut form, "library");
    assert_eq!(vm.selected_model(), Some(model.clone()));
    assert_published(tmp.path(), &model);
    assert!(!vm.can_cancel.get());
}

#[test]
#[ignore = "downloads and checks a real GGUF from the public Hub through the Forma controls"]
fn form_downloads_and_reopens_a_real_gguf() {
    use std::{
        sync::mpsc,
        time::{Duration, Instant},
    };
    let tmp = tempdir().unwrap();
    let (tx, rx) = mpsc::channel();
    let vm = DownloadsVm::open(tmp.path(), move || {
        let _ = tx.send(());
    })
    .unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    let i = index(&mut form, "search", 0);
    form.update(|r| {
        r.focus_control(i);
        r.text_insert("gemma 270M");
    })
    .unwrap();
    assert_eq!(vm.items.get().len(), 1);
    let model = vm.selected_model().unwrap();
    assert_eq!(model.title, "Gemma 3 270M IT");
    click(&mut form, "mainAction");
    let begin = Instant::now();
    let mut paused = false;
    let mut resumed = false;
    let mut progress = false;
    loop {
        rx.recv_timeout(Duration::from_secs(60))
            .expect("the download worker did not signal the UI");
        vm.poll();
        form.sync().unwrap();
        let status = vm
            .entries
            .borrow()
            .iter()
            .find(|e| e.id == model.id())
            .unwrap()
            .status
            .clone();
        match status {
            Status::Failed(message) => panic!("{message}"),
            Status::Busy(p)
                if p.phase == Phase::Downloading
                    && p.bytes > 0
                    && p.bytes < model.size() / 2
                    && !paused =>
            {
                shot(&mut form, "real-transfer");
                click(&mut form, "mainAction");
                paused = true;
            }
            Status::Paused if !resumed => {
                println!("Paused at {}", vm.note.get());
                shot(&mut form, "real-paused");
                click(&mut form, "mainAction");
                resumed = true;
            }
            Status::Busy(p)
                if p.phase == Phase::Downloading && p.bytes > model.size() / 2 && !progress =>
            {
                progress = true;
                shot(&mut form, "real-resumed");
            }
            Status::Ready => break,
            _ => (),
        }
        assert!(begin.elapsed() < Duration::from_secs(300));
    }
    println!(
        "{} bytes in {:?}, paused={paused}, resumed={resumed}",
        model.size(),
        begin.elapsed()
    );
    assert!(paused && resumed && progress);
    click(&mut form, "library");
    assert_eq!(vm.items.get().len(), 1);
    assert_eq!(vm.selected_model(), Some(model.clone()));
    shot(&mut form, "real-library");
    let path = vm.root.join(model.id()).join(model.files[0].name());
    assert_eq!(path.metadata().unwrap().len(), model.size());
    if let Some(bin) = std::env::var_os("ALLPAKA_INSPECT_BIN") {
        assert!(std::process::Command::new(bin)
            .arg("inspect")
            .arg(path)
            .status()
            .unwrap()
            .success());
    }
    drop(form);
    drop(vm);
    let reopened = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(reopened.clone()).unwrap();
    click(&mut form, "library");
    assert_eq!(reopened.selected_model(), Some(model));
}

#[test]
fn low_space_warns_before_starting_a_job_and_does_not_publish() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    vm.set_free(Some(100));
    vm.refresh();
    assert_eq!(vm.action.get(), "Проверить место");
    assert!(vm.status.get().contains("Не хватает"));
    click(&mut form, "mainAction");
    assert!(vm.queue.events.try_recv().is_err());
    assert!(vm
        .entries
        .borrow()
        .iter()
        .all(|e| matches!(e.status, Status::Available)));
}

#[test]
fn more_than_one_page_of_variants_can_be_navigated_in_both_directions() {
    let tmp = tempdir().unwrap();
    let models = (0..(2 * PAGE_SIZE + 1))
        .map(|i| {
            let mut model = crate::tests::sample();
            model.title = format!("Sample {i}");
            model.revision = format!("{i:040x}");
            model
        })
        .collect();
    let vm = DownloadsVm::new(
        Store::open(tmp.path()).unwrap(),
        Hub::new().unwrap(),
        models,
        || {},
    )
    .unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    assert_eq!(vm.title.get(), "Sample 0");
    click(&mut form, "next");
    assert_eq!(vm.title.get(), "Sample 64");
    click(&mut form, "next");
    assert_eq!(vm.title.get(), "Sample 128");
    click(&mut form, "previous");
    click(&mut form, "previous");
    assert_eq!(vm.title.get(), "Sample 0");
}

#[test]
fn native_tree_describes_actions_and_long_names_at_multiple_sizes() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    for (width, height) in [(800, 540), (900, 628), (1440, 900)] {
        vm.resize(width, height);
        let tree = form.runtime().unwrap().accessibility_tree();
        assert!(tree
            .nodes
            .iter()
            .any(|n| n.role.as_str() == "TextInput" && n.label == "Поиск моделей"));
        assert!(tree.nodes.iter().any(|n| n.key.ends_with(":choice")
            && n.label.contains("Q8_0")
            && n.label.contains("МиБ")));
        for ctrl in tree
            .nodes
            .iter()
            .filter(|n| matches!(n.role.as_str(), "Button" | "TextInput"))
        {
            assert!(!ctrl.label.is_empty(), "{}", ctrl.key);
            // AccessKit clips an offscreen row to its current viewport. Measure
            // the actual touch target after keyboard navigation reveals it.
            let [x, y, w, h] = if ctrl.key.ends_with(":choice") {
                form.update(|r| {
                    let i = (0..r.control_count())
                        .find(|i| r.control_key(*i) == ctrl.key)
                        .unwrap();
                    assert!(r.focus_control(i));
                    r.accessibility_tree()
                        .nodes
                        .into_iter()
                        .find(|n| n.key == ctrl.key)
                        .unwrap()
                        .bounds
                })
                .unwrap()
            } else {
                ctrl.bounds
            };
            assert!(
                w >= 24. && h >= 24. && x >= 0. && x + w <= width as f32,
                "{ctrl:?}"
            );
            assert!(y >= 0. && y + h <= height as f32, "{ctrl:?}");
        }
    }
}

#[test]
fn mcp_and_code_mode_control_the_same_queue_as_the_window() {
    use crate::{
        api::Api,
        tests::{assert_published, listener, request, respond, sample, PAYLOAD},
    };
    use clap::Parser;
    use serde_json::json;
    use std::{sync::mpsc, time::Duration};
    let tmp = tempdir().unwrap();
    let model = sample();
    let id = model.id();
    let (hub, listener) = listener();
    let library = Library::new(
        Store::open(tmp.path()).unwrap(),
        hub,
        vec![model.clone()],
        vec![],
        None,
    )
    .unwrap();
    let host = Client::serving(library).unwrap();
    let options = crate::Args::try_parse_from([
        "allpaka-model-manager",
        "--mcp",
        "--directory",
        tmp.path().to_str().unwrap(),
    ])
    .unwrap()
    .options;
    let (tx, rx) = mpsc::channel();
    let vm = DownloadsVm::connect(host, move || {
        let _ = tx.send(());
    })
    .unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    let mut api = Api::testing(Client::open(&options).unwrap());
    assert_eq!(
        api.call("models_sources", &json!({})).unwrap()["attached"],
        true
    );
    api.call("models_download", &json!({"id":id})).unwrap();
    let (blocked, _) = request(&listener);
    let await_text = |form: &mut Downloads, text: &str| {
        for _ in 0..12 {
            vm.poll();
            form.sync().unwrap();
            if vm.action.get() == text {
                return;
            }
            rx.recv_timeout(Duration::from_secs(6)).unwrap();
        }
        panic!("expected {text}, saw {}", vm.action.get())
    };
    await_text(&mut form, "Пауза");
    click(&mut form, "queue");
    click(&mut form, "mainAction");
    await_text(&mut form, "Продолжить");
    drop(blocked);
    assert_eq!(
        api.call("models_status", &json!({"id":id})).unwrap()["status"],
        "paused"
    );
    let result = api
        .call(
            "execute",
            &json!({"steps":[
        {"tool":"models_list","args":{"scope":"queue"},"as":"q"},
        {"tool":"models_resume","args":{"id":"$q.models.0.id"}}
    ],"return":"$s1.status"}),
        )
        .unwrap();
    assert_eq!(result["result"], "queued");
    let (stream, _) = request(&listener);
    respond(stream, "200 OK", PAYLOAD);
    click(&mut form, "library");
    await_text(&mut form, "Копировать команду запуска");
    assert_published(tmp.path(), &model);
    assert_eq!(
        api.call("models_list", &json!({"scope":"downloaded"}))
            .unwrap()["total"],
        1
    );
    drop(form);
    drop(vm);
    assert_eq!(
        api.call("models_status", &json!({"id":id})).unwrap()["downloaded"],
        true
    );
    assert_eq!(
        api.call("models_sources", &json!({})).unwrap()["attached"],
        false
    );
}

#[test]
fn repository_tabs_and_local_checks_have_accessible_actions() {
    let tmp = tempdir().unwrap();
    std::fs::write(tmp.path().join("Qwen test.gguf"), crate::tests::PAYLOAD).unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    let mut form = Downloads::new(vm.clone()).unwrap();
    for (key, count) in [("ms", 1), ("ollama", 1), ("https", 0), ("hf", 29)] {
        click(&mut form, key);
        assert_eq!(vm.provider.get(), key);
        assert_eq!(vm.items.get().len(), count);
    }
    click(&mut form, "library");
    assert_eq!(vm.items.get().len(), 1);
    assert_eq!(vm.status.get(), "Запуск не проверен");
    for key in ["copyPath", "mainAction", "probe", "reload"] {
        let _ = index(&mut form, key, 0);
    }
    let key = vm
        .entries
        .borrow()
        .iter()
        .find_map(|e| e.file_key.clone())
        .unwrap();
    vm.server.replace(Server::Online {
        models: [(key, "Qwen test".into())].into_iter().collect(),
    });
    vm.refresh();
    click(&mut form, "running");
    assert_eq!(vm.items.get().len(), 1);
    assert_eq!(vm.status.get(), "Работает в Allpaka");
    shot(&mut form, "running");
    vm.server.replace(Server::Offline);
    vm.refresh();
    assert!(vm.items.get().is_empty());
    assert!(!vm.ready.get());
    assert!(vm.empty.get().contains("недоступен"));
}

#[test]
fn copied_command_uses_the_selected_endpoint_and_quotes_paths() {
    let command = serve_command("/tmp/Model's a.gguf", Some("[::1]:9001".parse().unwrap()));
    assert!(command.ends_with(" --bind '[::1]:9001'"));
    #[cfg(not(windows))]
    assert!(command.contains(r#"--model '/tmp/Model'\''s a.gguf'"#));
    #[cfg(windows)]
    assert!(command.contains("--model '/tmp/Model''s a.gguf'"));
}

#[test]
#[ignore = "needs a local Allpaka instance serving one GGUF from ALLPAKA_TEST_LIBRARY"]
fn live_server_and_probe_in_form() {
    use std::time::{Duration, Instant};
    let addr = std::env::var("ALLPAKA_TEST_SERVER")
        .unwrap()
        .parse()
        .unwrap();
    let library = PathBuf::from(std::env::var_os("ALLPAKA_TEST_LIBRARY").unwrap());
    for located in [false, true] {
        let tmp = tempdir().unwrap();
        let roots = if located {
            vec![library.clone()]
        } else {
            vec![]
        };
        let lib = Library::new(
            Store::open(tmp.path()).unwrap(),
            Hub::new().unwrap(),
            catalog::bundled().unwrap(),
            roots,
            Some(addr),
        )
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let vm = DownloadsVm::connect(Client::private(lib), move || {
            let _ = tx.send(());
        })
        .unwrap();
        let mut form = Downloads::new(vm.clone()).unwrap();
        click(&mut form, "running");
        let deadline = Instant::now() + Duration::from_secs(180);
        let settle = |form: &mut Downloads, check: bool| loop {
            vm.poll();
            form.sync().unwrap();
            if vm.items.get().len() == 1
                && (!check || vm.entries.borrow().iter().any(|e| e.check.finished()))
            {
                break;
            }
            rx.recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .unwrap();
        };
        settle(&mut form, false);
        assert_eq!(vm.ready.get(), located);
        assert_eq!(vm.status.get(), "Работает в Allpaka");
        if located {
            click(&mut form, "probe");
            settle(&mut form, true);
            assert!(vm
                .entries
                .borrow()
                .iter()
                .any(|e| matches!(e.check, Check::Passed { .. })));
            shot(&mut form, "running-verified");
            click(&mut form, "library");
            shot(&mut form, "library-verified");
        } else {
            assert_eq!(vm.action.get(), "Копировать имя модели");
            shot(&mut form, "running-external");
        }
    }
}

#[test]
fn registered_https_catalogs_are_selectable_without_retyping() {
    let tmp = tempdir().unwrap();
    let vm = DownloadsVm::open(tmp.path(), || {}).unwrap();
    vm.indexes.replace(vec!["lab".into(), "team".into()]);
    let mut form = Downloads::new(vm.clone()).unwrap();
    click(&mut form, "https");
    assert_eq!(vm.query.get(), "lab");
    click(&mut form, "nextIndex");
    assert_eq!(vm.query.get(), "team");
    click(&mut form, "nextIndex");
    assert_eq!(vm.query.get(), "lab");
}
