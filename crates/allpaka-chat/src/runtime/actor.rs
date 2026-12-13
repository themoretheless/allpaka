//! The per-session actor: queued actions run one at a time, with
//! cancellation, and the session is persisted after each.

use crate::*;

struct SaveGate {
    latest_seq: std::sync::atomic::AtomicU64,
    io: std::sync::Mutex<()>,
}

fn save_gate(path: &std::path::Path) -> Arc<SaveGate> {
    static GATES: std::sync::OnceLock<Mutex<HashMap<std::path::PathBuf, Arc<SaveGate>>>> =
        std::sync::OnceLock::new();
    let key = path
        .parent()
        .and_then(|p| p.canonicalize().ok())
        .map(|p| p.join(path.file_name().unwrap_or_default()))
        .unwrap_or_else(|| path.to_path_buf());
    let mut map = GATES
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    Arc::clone(map.entry(key).or_insert_with(|| {
        Arc::new(SaveGate {
            latest_seq: std::sync::atomic::AtomicU64::new(0),
            io: std::sync::Mutex::new(()),
        })
    }))
}

pub(crate) fn save(app: &App, s: &Session) -> Result<()> {
    if s.ephemeral.is_some() {
        return Ok(());
    }
    let file = app.data.join(format!("{}.json", s.id));
    let gate = save_gate(&file);
    gate.latest_seq
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let bytes = serde_json::to_vec(s)?;
    let _io = gate
        .io
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::storage::atomic_write_bytes_with_sync(&file, &bytes, true)?;
    Ok(())
}
pub(crate) fn persist(app: &App, s: &SharedSession) {
    let mut s = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Err(e) = save(app, &s) {
        s.error = Some(format!("History could not be saved: {e}"));
    }
}
/// Persist a periodic streaming checkpoint on Tokio's blocking pool so
/// synchronous `sync_all` calls never stall async worker threads, while
/// `SaveGate` drops stale checkpoints if a newer snapshot has been queued.
pub(crate) fn persist_streaming(app: &App, s: &SharedSession) {
    let payload = {
        let guard = s.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.ephemeral.is_some() {
            return;
        }
        let file = app.data.join(format!("{}.json", guard.id));
        let gate = save_gate(&file);
        let seq = gate
            .latest_seq
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        (file, gate, seq, guard.clone())
    };
    let (file, gate, seq, snapshot) = payload;
    let shared = s.clone();
    let write = move || {
        let _io = gate
            .io
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if gate.latest_seq.load(std::sync::atomic::Ordering::SeqCst) != seq {
            return;
        }
        let result = serde_json::to_vec(&snapshot)
            .map_err(anyhow::Error::from)
            .and_then(|bytes| crate::storage::atomic_write_bytes_with_sync(&file, &bytes, true));
        if let Err(e) = result {
            // A synchronous save takes the locks in the opposite order.
            drop(_io);
            let mut state = shared
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if gate.latest_seq.load(std::sync::atomic::Ordering::SeqCst) == seq {
                state.error = Some(format!("History could not be saved: {e}"));
            }
        }
    };
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn_blocking(write);
    } else {
        write();
    }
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
