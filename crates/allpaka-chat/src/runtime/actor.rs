//! The per-session actor: queued actions run one at a time, with
//! cancellation, and the session is persisted after each.

use crate::*;

use std::path::{Path as FilePath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::SeqCst};

/// Everything that orders the writes of one conversation file.
struct SaveGate {
    file: PathBuf,
    /// Number of the newest state handed over for saving. An older one that
    /// has not been written yet is not worth writing any more.
    latest_seq: AtomicU64,
    io: Mutex<()>,
    queue: Mutex<SaveQueue>,
}

/// At most one snapshot waits behind the one being written: a newer one takes
/// its place, so a burst of messages costs two writes and two copies, not one
/// per message.
#[derive(Default)]
struct SaveQueue {
    next: Option<Snapshot>,
    writing: bool,
}

struct Snapshot {
    seq: u64,
    state: Session,
    shared: SharedSession,
}

type Gates = Mutex<HashMap<PathBuf, Arc<SaveGate>>>;

fn gates() -> &'static Gates {
    static GATES: std::sync::OnceLock<Gates> = std::sync::OnceLock::new();
    GATES.get_or_init(Default::default)
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn save_gate(path: &FilePath) -> Arc<SaveGate> {
    let key = path
        .parent()
        .and_then(|p| p.canonicalize().ok())
        .map(|p| p.join(path.file_name().unwrap_or_default()))
        .unwrap_or_else(|| path.to_path_buf());
    Arc::clone(lock(gates()).entry(key).or_insert_with(|| {
        Arc::new(SaveGate {
            file: path.to_path_buf(),
            latest_seq: AtomicU64::new(0),
            io: Mutex::new(()),
            queue: Mutex::default(),
        })
    }))
}

impl SaveGate {
    /// The snapshot to write next. The writer that finds none is done.
    fn take(&self, writer: bool) -> Option<Snapshot> {
        let mut queue = lock(&self.queue);
        let next = queue.next.take();
        if writer && next.is_none() {
            queue.writing = false;
        }
        next
    }

    /// Write the waiting snapshot, if there is one. It leaves the queue only
    /// under the file lock: whoever then holds that lock and finds the queue
    /// empty knows that nothing is left to write.
    fn write_next(&self, writer: bool) -> bool {
        let io = lock(&self.io);
        let Some(snapshot) = self.take(writer) else {
            return false;
        };
        if self.latest_seq.load(SeqCst) != snapshot.seq {
            return true;
        }
        let result = serde_json::to_vec(&snapshot.state)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| {
                crate::storage::atomic_write_bytes_with_sync(&self.file, &bytes, true)
            });
        // A synchronous save takes the two locks in the opposite order.
        drop(io);
        if let Err(e) = result {
            let mut state = lock(&snapshot.shared);
            if self.latest_seq.load(SeqCst) == snapshot.seq {
                state.error = Some(format!("History could not be saved: {e}"));
            }
        }
        true
    }
}

/// Save before returning, for a change that must not take effect unless it is
/// on disk. Outdates every snapshot [`persist`] has queued.
pub(crate) fn save(app: &App, s: &Session) -> Result<()> {
    if s.ephemeral.is_some() {
        return Ok(());
    }
    let file = app.data.join(format!("{}.json", s.id));
    let gate = save_gate(&file);
    gate.latest_seq.fetch_add(1, SeqCst);
    let bytes = serde_json::to_vec(s)?;
    let _io = lock(&gate.io);
    crate::storage::atomic_write_bytes_with_sync(&file, &bytes, true)?;
    Ok(())
}

/// Save the current state in the background: the caller pays for a copy, not
/// for serialization and two `sync_all` calls under the session lock.
///
/// The file may trail the session by the snapshot in flight. A crash loses
/// that much; an orderly exit does not, see [`flush_saves`].
pub(crate) fn persist(app: &App, s: &SharedSession) {
    let gate = {
        let state = lock(s);
        if state.ephemeral.is_some() {
            return;
        }
        let gate = save_gate(&app.data.join(format!("{}.json", state.id)));
        // Numbered and queued under the session lock, so that the order of
        // the snapshots is the order of the changes.
        let seq = gate.latest_seq.fetch_add(1, SeqCst) + 1;
        let mut queue = lock(&gate.queue);
        queue.next = Some(Snapshot {
            seq,
            state: state.clone(),
            shared: s.clone(),
        });
        if std::mem::replace(&mut queue.writing, true) {
            return;
        }
        drop(queue);
        gate
    };
    let write = move || while gate.write_next(true) {};
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn_blocking(write);
    } else {
        write();
    }
}

/// Write out what [`persist`] has queued and wait for the writes in flight.
/// To be called before the process exits.
pub fn flush_saves() {
    let gates: Vec<_> = lock(gates()).values().cloned().collect();
    for gate in gates {
        while gate.write_next(false) {}
    }
}

/// Remove a conversation file for good: a snapshot still queued must not
/// bring it back.
pub(crate) fn remove_saved(app: &App, id: &str) {
    let file = app.data.join(format!("{id}.json"));
    let gate = save_gate(&file);
    gate.latest_seq.fetch_add(1, SeqCst);
    lock(&gate.queue).next = None;
    let _io = lock(&gate.io);
    let _ = std::fs::remove_file(&file);
}

#[derive(Debug)]
pub(crate) enum TurnOutcome {
    Complete,
    NoProgress,
    GoalIncomplete,
    TokenLimit,
    Compacted,
}

pub(crate) async fn cancel(
    app: &App,
    task: &mut Option<JoinHandle<Result<TurnOutcome>>>,
    s: &SharedSession,
) {
    if let Some(t) = task.take() {
        t.abort();
        let _ = t.await;
    }
    let id = s
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .id
        .clone();
    app.interactions.cancel_waiters(&id);
    let mut s = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    interaction::clear_pending_fields(&mut s);
    s.active_ptc_subcall = None;
    s.background_continuation_epoch = s.background_continuation_epoch.wrapping_add(1);
    s.close_pending_tools();
    // A stopped swarm wave leaves reports that will never finish; say so instead
    // of showing a member that looks like it is still thinking.
    for message in s.messages.iter_mut().rev() {
        if message.swarm.is_empty() {
            continue;
        }
        message.stop_dialogue("Отменено пользователем");
        for report in &mut message.swarm {
            if report.status.unfinished() {
                report.status = MemberStatus::Cancelled;
                if report.error.is_none() {
                    report.error = Some("Отменено пользователем".into());
                }
            }
        }
        break;
    }
    s.status = SessionStatus::Paused;
    if s.notice.as_deref() == Some("Сжатие контекста…") {
        s.notice = None;
    }
}
pub(crate) async fn actor(app: App, s: SharedSession, mut rx: mpsc::Receiver<Action>) {
    let mut task: Option<JoinHandle<Result<TurnOutcome>>> = None;
    let mut paused = true;
    loop {
        if !paused && task.is_none() {
            let pending = {
                let mut s = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if s.folder != HistoryFolder::Active {
                    paused = true;
                    None
                } else if s.queue.is_empty() {
                    None
                } else {
                    Some(s.queue.remove(0))
                }
            };
            if let Some(p) = pending {
                {
                    let mut s = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    s.settings = p.settings.clone();
                    s.status = SessionStatus::Running;
                    s.error = None;
                    s.notice = None;
                    s.step = 0;
                    if s.messages.is_empty() {
                        s.title = p.text.chars().take(60).collect();
                    }
                    let mut message = Message::text("user", p.text);
                    message.images = p.images;
                    message.citations = p.citations;
                    message.context_budget = p.context_budget;
                    s.messages.push(message);
                    if s.settings.mode == Mode::Goal && !p.continuation {
                        let origin = s.messages.len() - 1;
                        if let Err(error) = plan::start_goal(&mut s, origin) {
                            s.status = SessionStatus::Error;
                            s.error = Some(error.to_string());
                        }
                    }
                }
                persist(&app, &s);
                if s.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .status
                    == SessionStatus::Error
                {
                    paused = true;
                    continue;
                }
                task = Some(tokio::spawn(turn(app.clone(), s.clone(), None)));
            }
        }
        tokio::select! {
            command=rx.recv() => {
                let Some(mut a)=command else { cancel(&app,&mut task,&s).await;break; };
                let reply=a.reply.take();
                let mut rejection=None;
                let mut retry_member=None;
                match a.kind {
                    ActionKind::Compact => {
                        if task.is_some() { rejection=Some("Stop generation before manual compaction".into()); }
                        else {
                            {let mut state=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);if let Some(settings)=a.settings {state.settings=settings;}state.status=SessionStatus::Running;state.error=None;state.notice=Some("Сжатие контекста…".into());}
                            paused=true;
                            let app=app.clone();let s=s.clone();
                            task=Some(tokio::spawn(async move {compact::run(&app,&s,true,None).await?;Ok(TurnOutcome::Compacted)}));
                        }
                    },
                    ActionKind::RetryMember => {
                        if task.is_some() { rejection=Some("Дождитесь окончания хода или нажмите «Стоп»".into()); }
                        else {
                            let mut state=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                            if state.settings.mode!=Mode::Swarm { rejection=Some("Повтор участника доступен, пока режим разговора — Swarm".into()); }
                            else { state.status=SessionStatus::Running;state.error=None;retry_member=Some(a.text.trim().to_string()); }
                        }
                    },
                    ActionKind::BackgroundDone => {
                        let mut state=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if a.wake_epoch==Some(state.background_continuation_epoch) && !paused && state.folder==HistoryFolder::Active && matches!(state.settings.mode,Mode::Auto|Mode::Goal) && state.queue.len()<32 {
                            let settings=state.settings.clone();state.queue.push(Pending{citations:vec![],context_budget:None,continuation:true,images:vec![],text:a.text,settings});
                        }
                    },
                    ActionKind::Stop => { cancel(&app,&mut task,&s).await;paused=true; },
                    ActionKind::Resume => {
                        paused=false;
                        let mut s=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        if task.is_none() {
                            let truncated=s.messages.last().is_some_and(|m|m.truncated);
                            if truncated || s.queue.is_empty() {
                                let settings=a.settings.unwrap_or_else(||s.settings.clone());
                                let text=if truncated {"The previous response reached its output token limit. Continue the unfinished answer without repeating existing text. Any incomplete tool calls were NOT executed: regenerate the necessary calls in full, never continue partial JSON. Do not repeat previously completed side effects."} else {"Continue the task from the current state. Do not repeat completed side effects."};
                                s.queue.insert(0,Pending{citations:vec![],context_budget:None,continuation:true,images:vec![],text:text.into(),settings});
                            }
                        }
                    },
                    ActionKind::ClearQueue => { let mut s=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);s.queue.clear();s.steering.clear(); },
                    ActionKind::Steer if task.is_some() => { let mut s=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);if s.steering.len()<32 {s.steering.push(a.text);}else{rejection=Some("Steering queue is full".to_string());s.error=rejection.clone();} },
                    ActionKind::Send | ActionKind::SendNow | ActionKind::Steer => {
                        if a.kind==ActionKind::SendNow {cancel(&app,&mut task,&s).await;}
                        let mut s=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                        let settings=a.settings.unwrap_or_else(||s.settings.clone());
                        let p=Pending{citations:a.citations,context_budget:a.context_budget,continuation:a.kind==ActionKind::Steer,images:a.images,text:a.text,settings};
                        if s.queue.len()>=32 && a.kind!=ActionKind::SendNow {rejection=Some("Message queue is full".to_string());s.error=rejection.clone();} else {
                            if a.kind==ActionKind::SendNow {s.queue.insert(0,p);} else {s.queue.push(p);}
                            paused=false;
                        }
                    },
                    // answered by the handler before anything is queued
                    ActionKind::Rename | ActionKind::Move | ActionKind::Undo => {}
                }
                persist(&app,&s);
                if let Some(reply)=reply {let _=reply.send(rejection.map_or(Ok(()),Err));}
                if let Some(label)=retry_member { task=Some(tokio::spawn(turn(app.clone(), s.clone(), Some(label)))); }
            },
            result=async { task.as_mut().unwrap().await },if task.is_some()=>{
                task=None;
                { let mut s=s.lock().unwrap_or_else(std::sync::PoisonError::into_inner); match result {
                    Ok(Ok(TurnOutcome::Compacted))=>{s.status=if s.queue.is_empty(){SessionStatus::Idle}else{SessionStatus::Paused};paused=true;},
                    Ok(Ok(TurnOutcome::TokenLimit))=>{
                        s.status=SessionStatus::Paused;paused=true;s.unread=true;
                        s.notice=Some(format!("Достигнут лимит {} токенов. Частичный ответ сохранён; незавершённые инструменты не выполнялись. Можно увеличить лимит ответа и нажать «Продолжить».",s.settings.max_output_tokens));
                    },
                    Ok(Ok(TurnOutcome::NoProgress))=>{s.status=SessionStatus::Paused;paused=true;s.unread=true;s.notice=Some("Три одинаковых вызова инструмента подряд завершились одной и той же ошибкой. История сохранена. Уточните задачу или нажмите «Продолжить», чтобы повторить попытку.".into());},
                    Ok(Ok(TurnOutcome::GoalIncomplete))=>{s.status=SessionStatus::Paused;paused=true;s.unread=true;s.notice=Some("Цель не завершена: в плане остались незакрытые этапы или отсутствуют критерии и заявленные подтверждения. Прогресс сохранён. Уточните задачу или нажмите «Продолжить».".into());},
                    Ok(Ok(TurnOutcome::Complete))=>{
                        s.status=SessionStatus::Idle;s.unread=true;
                        if !s.steering.is_empty(){let settings=s.settings.clone();s.queue.insert(0,Pending{citations:vec![],context_budget:None,continuation:true,images:vec![],text:"Apply the pending user steering to the current task.".into(),settings});}
                    },
                    Ok(Err(e))=>{s.notice=None;s.status=SessionStatus::Error;s.error=Some(format!("{e:#}"));s.close_pending_tools();s.unread=true;paused=true;},
                    Err(e)=>{s.notice=None;s.status=SessionStatus::Error;s.error=Some(format!("Task failed: {e}"));s.close_pending_tools();s.unread=true;paused=true;},
                } }
                persist(&app,&s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness_refine::tests::{auto_settings, fixture, say, Fixture};

    fn shared(text: &str) -> SharedSession {
        let mut session = Session::new(crate::evaluation::new_id(), auto_settings());
        session.messages.push(Message::text("user", text));
        Arc::new(Mutex::new(session))
    }
    fn file(f: &Fixture, s: &SharedSession) -> PathBuf {
        f.data.join(format!("{}.json", lock(s).id))
    }
    fn stored(f: &Fixture, s: &SharedSession) -> Session {
        serde_json::from_slice(&std::fs::read(file(f, s)).unwrap()).unwrap()
    }
    fn finish(f: Fixture) {
        f.server.abort();
        f.remove();
    }

    /// While one write is in flight the rest of a burst takes one slot, and
    /// what ends up on disk is the last state.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_burst_keeps_one_waiting_snapshot_and_writes_the_last() {
        let f = fixture(|_| say("")).await;
        let s = shared("0");
        let gate = save_gate(&file(&f, &s));
        let io = lock(&gate.io);
        for i in 1..=50 {
            lock(&s).messages.push(Message::text("user", i.to_string()));
            persist(&f.app, &s);
        }
        // The caller never waited for the disk.
        assert!(!file(&f, &s).exists());
        assert_eq!(gate.latest_seq.load(SeqCst), 50);
        drop(io);
        flush_saves();
        assert_eq!(stored(&f, &s).messages.len(), 51);
        assert!(lock(&gate.queue).next.is_none());
        finish(f);
    }

    /// [`flush_saves`] sees a snapshot either in the queue or behind the file
    /// lock. A writer that took it out before it held the lock would hide it
    /// from both, and the process would exit without it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_snapshot_stays_queued_until_its_writer_holds_the_file() {
        let f = fixture(|_| say("")).await;
        let s = shared("text");
        let gate = save_gate(&file(&f, &s));
        let io = lock(&gate.io);
        persist(&f.app, &s);
        // Time for the writer to start and run into the lock.
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert!(lock(&gate.queue).next.is_some());
        drop(io);
        flush_saves();
        assert_eq!(stored(&f, &s).messages.len(), 1);
        finish(f);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_queued_snapshot_does_not_bring_a_deleted_conversation_back() {
        let f = fixture(|_| say("")).await;
        let s = shared("text");
        save(&f.app, &lock(&s)).unwrap();
        let gate = save_gate(&file(&f, &s));
        let io = lock(&gate.io);
        persist(&f.app, &s);
        persist(&f.app, &s);
        let queued = gate.latest_seq.load(SeqCst);
        let id = lock(&s).id.clone();
        std::thread::scope(|scope| {
            let removal = scope.spawn(|| remove_saved(&f.app, &id));
            while gate.latest_seq.load(SeqCst) == queued {
                std::thread::yield_now();
            }
            drop(io);
            removal.join().unwrap();
        });
        flush_saves();
        assert!(!file(&f, &s).exists());
        finish(f);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_synchronous_save_outdates_what_is_queued() {
        let f = fixture(|_| say("")).await;
        let s = shared("old");
        let gate = save_gate(&file(&f, &s));
        let io = lock(&gate.io);
        persist(&f.app, &s);
        persist(&f.app, &s);
        lock(&s).title = "new".into();
        let queued = gate.latest_seq.load(SeqCst);
        std::thread::scope(|scope| {
            let saving = scope.spawn(|| save(&f.app, &lock(&s)).unwrap());
            while gate.latest_seq.load(SeqCst) == queued {
                std::thread::yield_now();
            }
            drop(io);
            saving.join().unwrap();
        });
        flush_saves();
        assert_eq!(stored(&f, &s).title, "new");
        finish(f);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_background_write_is_reported_on_the_session() {
        let f = fixture(|_| say("")).await;
        let s = shared("text");
        // A directory in the way of the file.
        std::fs::create_dir_all(file(&f, &s).join("in-the-way")).unwrap();
        persist(&f.app, &s);
        flush_saves();
        // The writer reports after it lets go of the file.
        for _ in 0..500 {
            if lock(&s).error.is_some() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let error = lock(&s).error.clone().unwrap();
        assert!(error.starts_with("History could not be saved"), "{error}");
        finish(f);
    }

    /// What appending a message costs the thread that appends it.
    ///
    /// ```sh
    /// cargo test -p allpaka-chat --lib --locked --release persist_cost -- --ignored --nocapture
    /// ```
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "CPU and disk A/B for saving a session"]
    async fn persist_cost() {
        let f = fixture(|_| say("")).await;
        for messages in [200, 2_000] {
            let s = shared("0");
            for i in 0..messages {
                let text = format!("{i}:{}", "z".repeat(4_000));
                lock(&s).messages.push(Message::text("user", text));
            }
            let mut waited: [Vec<f64>; 2] = Default::default();
            for _ in 0..15 {
                let t = std::time::Instant::now();
                save(&f.app, &lock(&s)).unwrap();
                waited[0].push(t.elapsed().as_secs_f64() * 1e3);
                let t = std::time::Instant::now();
                persist(&f.app, &s);
                waited[1].push(t.elapsed().as_secs_f64() * 1e3);
                flush_saves();
            }
            for list in &mut waited {
                list.sort_by(f64::total_cmp);
            }
            println!(
                "{messages} messages: before returning {:.2} ms (min {:.2}), in the background {:.2} ms (min {:.2})",
                waited[0][7], waited[0][0], waited[1][7], waited[1][0]
            );
        }
        finish(f);
    }
}
