use super::*;

/// Per-task size cap shared by `start_api` and `fit_preview_api`; the preview
/// must refuse exactly what a start would refuse.
const MAX_TASK_BYTES: usize = 16_000;

pub(super) fn bad(e: impl ToString) -> crate::ApiError {
    error(StatusCode::BAD_REQUEST, e)
}
pub(crate) async fn start_api(
    State(app): State<App>,
    Json(mut request): Json<StartRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        if !(1..=4).contains(&request.k) {
            return Err(bad("k must be between 1 and 4"));
        }
        if request.validation.runs > 4 {
            return Err(bad("validation.runs must be between 0 and 4"));
        }
        if request.tasks.len() > 20
            || request
                .tasks
                .iter()
                .any(|t| t.trim().is_empty() || t.len() > 16_000)
        {
            return Err(bad("Give at most 20 non-empty tasks of up to 16000 bytes"));
        }
        if request
            .rubric
            .as_ref()
            .is_some_and(|r| r.trim().is_empty() || r.len() > 16_000)
        {
            return Err(bad("Rubric must be 1–16000 bytes"));
        }
        if app.harness_jobs.running.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len() >= 2 {
            return Err(error(
                StatusCode::TOO_MANY_REQUESTS,
                "Two harness jobs are already running",
            ));
        }
        let session = app
            .sessions
            .lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&request.session_id)
            .map(|(s, _)| s.clone())
            .ok_or_else(|| error(StatusCode::NOT_FOUND, "Conversation not found"))?;
        let (mut executor, task) = {
            let s = session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            let task = s
                .goal
                .as_ref()
                .and_then(|g| s.messages.get(g.message_index))
                .or_else(|| {
                    s.messages.iter().rev().find(|m| {
                        m.role == "user"
                            && !m.content.starts_with("Continue the task")
                            && !m.content.starts_with("Goal continuation")
                    })
                })
                .map(|m| m.content.clone())
                .unwrap_or_default();
            (s.settings.clone(), task)
        };
        if request.job_mode == JobMode::Fit && request.dataset.is_none() {
            return Err(bad("Dataset fit requires a dataset"));
        }
        let mut dataset_identity = None;
        let (tasks, references, sample_ids) = match &request.dataset {
            Some(source) => {
                if !request.tasks.is_empty() {
                    return Err(bad("Give either tasks or a dataset, not both"));
                }
                let dataset = app
                    .evaluation
                    .load(&source.id, source.version)
                    .map_err(bad)?;
                if source
                    .sha256
                    .as_ref()
                    .is_some_and(|sha256| sha256 != &dataset.sha256)
                {
                    return Err(bad(
                        "The dataset changed after fit-preview; review the new split before starting",
                    ));
                }
                if dataset.project_id != executor.project_id {
                    return Err(bad("The dataset belongs to another project"));
                }
                dataset_identity = Some((
                    dataset.id.clone(),
                    dataset.version,
                    dataset.sha256.clone(),
                ));
                let minimum = if request.job_mode == JobMode::Fit { 2 } else { 1 };
                let limit = source.limit.unwrap_or(20).clamp(minimum, 20);
                dataset
                    .samples
                    .iter()
                    .take(limit)
                    .map(|sample| {
                        let mut task = sample.input.clone();
                        if !sample.contexts.is_empty() {
                            task.push_str(&format!("\n\nContext:\n{}", sample.contexts.join("\n\n")));
                        }
                        (
                            task,
                            sample.expected_output.clone(),
                            Some(sample.id.clone()),
                        )
                    })
                    .fold(
                        (vec![], vec![], vec![]),
                        |(mut tasks, mut references, mut sample_ids), (task, reference, sample_id)| {
                            tasks.push(task);
                            references.push(reference);
                            sample_ids.push(sample_id);
                            (tasks, references, sample_ids)
                        },
                    )
            }
            None if request.tasks.is_empty() => (vec![task], vec![], vec![]),
            None => (request.tasks.clone(), vec![], vec![]),
        };
        if tasks.is_empty() || tasks[0].trim().is_empty() {
            return Err(bad("The conversation has no task to refine on"));
        }
        if tasks.iter().any(|t| t.len() > MAX_TASK_BYTES) {
            return Err(bad("A task exceeds 16000 bytes"));
        }
        let fit = match (request.job_mode, dataset_identity) {
            (JobMode::Fit, Some((dataset_id, version, sha256))) => {
                let (train, holdout, budget) = fit::split_samples(
                    &sample_ids,
                    &sha256,
                    request.k,
                    request.validation.runs,
                )
                .map_err(bad)?;
                Some(FitSpec {
                    dataset_id,
                    version,
                    sha256,
                    train,
                    holdout,
                    budget,
                })
            }
            (JobMode::Fit, None) => return Err(bad("Dataset fit requires a dataset")),
            (JobMode::Stream, _) => None,
        };
        if let Some(external) = &request.external {
            match request.execution {
                Some(ProbeExecution::TrustedUnsandboxed) => {}
                Some(ProbeExecution::Sandboxed) if external.network => {}
                Some(ProbeExecution::Sandboxed) => {
                    return Err(bad(
                        "A sandboxed external executor requires explicit external.network=true for its model API",
                    ));
                }
                _ => {
                    return Err(bad(
                        "An external executor requires execution=trusted_unsandboxed or execution=sandboxed",
                    ));
                }
            }
            if external.command.trim().is_empty() || external.command.len() > 2000 {
                return Err(bad("The external command must be 1–2000 bytes"));
            }
            if !crate::plugins::tool_unlocked(&app.plugins, "run_command") {
                return Err(bad(
                    "An external executor runs a command: enable the command plugin first",
                ));
            }
        } else if request.execution.is_none() {
            request.execution = Some(ProbeExecution::FilesOnly);
        }
        match executor.mode {
            Mode::Swarm => {
                return Err(bad(
                    "Harness refinement runs single-agent modes; switch away from Swarm",
                ))
            }
            Mode::Goal => executor.mode = Mode::Auto,
            _ => {}
        }
        crate::validate_settings(&executor, &app).map_err(bad)?;
        let base_revision = harness::active_revision(&app.data, &executor.project_id)
            .map_err(bad)?
            .map(|r| r.id);
        let id = crate::evaluation::new_id();
        let job = JobRecord {
            id: id.clone(),
            project_id: executor.project_id.clone(),
            request,
            tasks,
            references,
            sample_ids,
            fit,
            executor,
            base_revision,
            created_ms: harness::now_ms(),
            status: "queued".into(),
            events: vec![],
            results: vec![],
            warnings: vec![],
            error: None,
        };
        write_json(&jobs_dir(&app.data).join(&id).join("job.json"), &job).map_err(bad)?;
        spawn(app.clone(), id);
        Ok(Json(json!(job)))
    })
    .await
}
/// Compute the exact fit split and budget without creating or running a job.
/// Expected outputs are intentionally absent from this preview.
pub(crate) async fn fit_preview_api(
    State(app): State<App>,
    Json(request): Json<StartRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        if !(1..=4).contains(&request.k) || request.validation.runs > 4 {
            return Err(bad("k must be 1–4 and validation.runs must be 0–4"));
        }
        let source = request
            .dataset
            .as_ref()
            .context("Dataset fit requires a dataset")
            .map_err(bad)?;
        let project_id = app
            .sessions
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&request.session_id)
            .and_then(|(session, _)| {
                session
                    .lock()
                    .ok()
                    .map(|session| session.settings.project_id.clone())
            })
            .ok_or_else(|| error(StatusCode::NOT_FOUND, "Conversation not found"))?;
        let dataset = app
            .evaluation
            .load(&source.id, source.version)
            .map_err(bad)?;
        if dataset.project_id != project_id {
            return Err(bad("The dataset belongs to another project"));
        }
        let samples: Vec<_> = dataset
            .samples
            .iter()
            .take(source.limit.unwrap_or(20).clamp(2, 20))
            .map(|sample| {
                let mut task = sample.input.clone();
                if !sample.contexts.is_empty() {
                    task.push_str(&format!("\n\nContext:\n{}", sample.contexts.join("\n\n")));
                }
                (Some(sample.id.clone()), task)
            })
            .collect();
        let sample_ids: Vec<Option<String>> =
            samples.iter().map(|sample| sample.0.clone()).collect();
        // Start rejects an oversized task, so the preview that authorises it
        // must reject the same task.
        if samples.iter().any(|(_, task)| task.len() > MAX_TASK_BYTES) {
            return Err(bad("A task exceeds 16000 bytes"));
        }
        let (train, holdout, budget) = fit::split_samples(
            &sample_ids,
            &dataset.sha256,
            request.k,
            request.validation.runs,
        )
        .map_err(bad)?;
        let split_samples = |indices: &[usize], role: &str| {
            indices
                .iter()
                .map(|index| {
                    json!({
                        "index": index,
                        "sample_id": samples[*index].0,
                        "task": samples[*index].1,
                        "role": role,
                    })
                })
                .collect::<Vec<_>>()
        };
        let fit = FitSpec {
            dataset_id: dataset.id,
            version: dataset.version,
            sha256: dataset.sha256,
            train: train.clone(),
            holdout: holdout.clone(),
            budget,
        };
        Ok(Json(json!({
            "fit": fit,
            "train": split_samples(&train, "train"),
            "holdout": split_samples(&holdout, "holdout"),
        })))
    })
    .await
}

#[derive(Deserialize)]
pub(crate) struct ProjectQuery {
    pub(super) project_id: String,
}
pub(crate) async fn list_api(
    State(app): State<App>,
    Query(q): Query<ProjectQuery>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        let mut jobs = vec![];
        if let Ok(entries) = std::fs::read_dir(jobs_dir(&app.data)) {
            for entry in entries.flatten() {
                if let Ok(job) = load_job(&app.data, &entry.file_name().to_string_lossy()) {
                    if job.project_id == q.project_id {
                        jobs.push(json!({"id":job.id,"status":job.status,"created_ms":job.created_ms,"k":job.request.k,"mode":job.request.mode,"job_mode":job.request.job_mode,"fit":job.fit,"agentic":job.request.agentic,"tasks":job.tasks.len(),"done":job.results.len(),"task":job.tasks[0].chars().take(120).collect::<String>()}));
                    }
                }
            }
        }
        jobs.sort_by_key(|j| std::cmp::Reverse(j["created_ms"].as_u64()));
        jobs.truncate(50);
        Ok(Json(json!({"jobs": jobs})))
    })
    .await
}
pub(crate) async fn get_api(State(app): State<App>, Path(id): Path<String>) -> ApiResult<Value> {
    crate::blocking(move || {
        let job = load_job(&app.data, &id).map_err(crate::not_found)?;
        let base = job
            .base_revision
            .as_deref()
            .and_then(|r| harness::load_revision(&app.data, r).ok())
            .map(|r| r.tree)
            .unwrap_or_default();
        let diffs: Vec<harness::Diff> = job
            .results
            .iter()
            .map(|r| harness::diff(&base, &r.outcome.tree))
            .collect();
        let active = harness::active_revision(&app.data, &job.project_id)
            .ok()
            .flatten()
            .map(|r| r.id);
        Ok(Json(json!({"job": job, "diffs": diffs, "active": active})))
    })
    .await
}
pub(crate) async fn cancel_api(State(app): State<App>, Path(id): Path<String>) -> ApiResult<Value> {
    crate::blocking(move || {
        let handle = app
            .harness_jobs
            .running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&id);
        if let Some(handle) = handle {
            handle.abort();
        }
        let job = update_job(&app.data, &id, |j| {
            if matches!(j.status.as_str(), "running" | "queued") {
                j.status = "cancelled".into();
                j.events.push("cancelled".into());
            }
        })
        .map_err(crate::not_found)?;
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("allpaka-harness").join(&id));
        Ok(Json(json!(job)))
    })
    .await
}
pub(crate) async fn resume_api(State(app): State<App>, Path(id): Path<String>) -> ApiResult<Value> {
    crate::blocking(move || {
        let job = load_job(&app.data, &id).map_err(crate::not_found)?;
        if app
            .harness_jobs
            .running
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contains_key(&id)
            || job.status == "completed"
        {
            return Err(bad("Job is running or already completed"));
        }
        spawn(app.clone(), id);
        Ok(Json(json!({"resumed": true})))
    })
    .await
}
/// Make one task's result (`{"task": index}`, default the last task with a
/// new revision) the project's active harness.
pub(crate) async fn adopt_api(
    State(app): State<App>,
    Path(id): Path<String>,
    Json(body): Json<Value>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        let job = load_job(&app.data, &id).map_err(crate::not_found)?;
        let result = match body.get("task").and_then(Value::as_u64) {
            Some(index) => job.results.iter().find(|r| r.index as u64 == index),
            None => job.results.iter().rev().find(|r| r.revision.is_some()),
        };
        if result.is_some_and(|r| {
            r.outcome
                .validation
                .as_ref()
                .is_some_and(|validation| validation.status == ValidationStatus::RegressionObserved)
        }) && body.get("override_regression").and_then(Value::as_bool) != Some(true)
        {
            return Err(error(
                StatusCode::CONFLICT,
                "Fresh validation observed a regression. Adopt only after reviewing the comparisons; to override, set override_regression=true.",
            ));
        }
        let revision = result
            .and_then(|r| r.revision.clone())
            .ok_or_else(|| bad("The job kept the current harness; nothing to adopt"))?;
        harness::activate(&app.data, &job.project_id, Some(&revision)).map_err(bad)?;
        Ok(Json(json!({"active": revision})))
    })
    .await
}
