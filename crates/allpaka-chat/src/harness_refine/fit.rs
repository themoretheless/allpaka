use super::*;

/// Deterministic 80/20 split (at least one holdout), based on dataset identity
/// and stable sample IDs rather than filesystem or request ordering.
pub(super) fn split_samples(
    sample_ids: &[Option<String>],
    dataset_sha256: &str,
    k: usize,
    validation_runs: usize,
) -> Result<(Vec<usize>, Vec<usize>, FitBudget)> {
    if sample_ids.len() < 2 || sample_ids.iter().any(Option::is_none) {
        bail!("Dataset fit needs at least two samples with stable IDs");
    }
    let holdout_count = (sample_ids.len() / 5).max(1);
    let mut shuffled: Vec<usize> = (0..sample_ids.len()).collect();
    shuffled.sort_by_key(|index| {
        harness::fingerprint(&Tree::from([
            ("dataset_sha256".to_string(), dataset_sha256.to_string()),
            (
                "sample_id".to_string(),
                sample_ids[*index].clone().unwrap_or_default(),
            ),
        ]))
    });
    let mut holdout = shuffled[..holdout_count].to_vec();
    let mut train = shuffled[holdout_count..].to_vec();
    train.sort_unstable();
    holdout.sort_unstable();
    let budget = FitBudget {
        train_rollouts: 4 * k * train.len(),
        proposer_stages: 3 * k,
        holdout_rollouts: 2 * validation_runs * holdout.len(),
    };
    Ok((train, holdout, budget))
}

struct FitEngine {
    sample_ids: Vec<String>,
    engines: Vec<StudioEngine>,
    /// The outer search gate counts aggregate candidates; this gate preserves
    /// the same concurrency bound for their physical per-sample rollouts.
    rollout_gate: std::sync::Arc<tokio::sync::Semaphore>,
}

fn aggregate_run(label: &str, sample_ids: &[String], mut runs: Vec<RunView>) -> RunView {
    let delivered = runs.iter().filter(|run| run.delivered).count();
    let mut answer = format!(
        "# Aggregate train result: {delivered}/{} delivered\n",
        runs.len()
    );
    let mut trajectory = String::new();
    let mut changes = String::new();
    let mut warnings = vec![];
    for (sample_id, run) in sample_ids.iter().zip(&mut runs) {
        run.label = format!("{sample_id}/{}", run.label);
        answer.push_str(&format!(
            "\n## Sample {sample_id}\nOutcome: {}\nDelivered: {}\n\n{}\n",
            run.outcome,
            run.delivered,
            clip(&run.answer, 16_000)
        ));
        trajectory.push_str(&format!(
            "\n# SAMPLE {sample_id}\n{}\n",
            clip(&run.trajectory, 24_000)
        ));
        if !run.changes.is_empty() {
            changes.push_str(&format!("\n# SAMPLE {sample_id}\n{}\n", run.changes));
        }
        warnings.extend(
            run.warnings
                .iter()
                .map(|warning| format!("{sample_id}: {warning}")),
        );
    }
    let complete = delivered == runs.len();
    let error_class = if complete {
        Some("complete".into())
    } else if runs
        .iter()
        .any(|run| run.error_class.as_deref() == Some("timeout"))
    {
        Some("timeout".into())
    } else {
        Some("partial_delivery".into())
    };
    let workspace_fingerprint = harness::fingerprint(&Tree::from([(
        "workspaces".to_string(),
        runs.iter()
            .map(|run| run.workspace_fingerprint.clone().unwrap_or_default())
            .collect::<Vec<_>>()
            .join("\n"),
    )]));
    let duration_ms = runs.iter().filter_map(|run| run.duration_ms).max();
    let steps = runs
        .iter()
        .any(|run| run.steps.is_some())
        .then(|| runs.iter().map(|run| run.steps.unwrap_or_default()).sum());
    let usage = json!({
        "available": runs.iter().any(|run| run.usage.is_some()),
        "samples": runs.iter().zip(sample_ids).map(|(run, id)| {
            json!({"sample_id": id, "usage": run.usage})
        }).collect::<Vec<_>>(),
    });
    RunView {
        label: label.into(),
        delivered: complete,
        outcome: format!("{delivered}/{} train samples delivered", runs.len()),
        answer,
        changes,
        trajectory,
        workspace_fingerprint: Some(workspace_fingerprint),
        duration_ms,
        steps,
        usage: Some(usage),
        error_class,
        warnings,
        ..RunView::default()
    }
}

impl Engine for FitEngine {
    fn rollout<'a>(&'a self, label: &'a str, tree: &'a Tree) -> BoxFuture<'a, Result<RunView>> {
        Box::pin(async move {
            let labels: Vec<String> = self
                .sample_ids
                .iter()
                .map(|sample_id| format!("{sample_id}-{label}"))
                .collect();
            let futures: Vec<_> = self
                .engines
                .iter()
                .zip(&labels)
                .map(|(engine, sample_label)| {
                    let gate = self.rollout_gate.clone();
                    async move {
                        let _permit = gate.acquire_owned().await?;
                        engine.rollout(sample_label, tree).await
                    }
                })
                .collect();
            let runs = futures_util::future::join_all(futures)
                .await
                .into_iter()
                .enumerate()
                .map(|(index, result)| match result {
                    Ok(run) => run,
                    Err(error) => RunView {
                        label: labels[index].clone(),
                        outcome: format!("error: {error:#}"),
                        error_class: Some(turn_error_class(&format!("{error:#}")).into()),
                        ..RunView::default()
                    },
                })
                .collect();
            Ok(aggregate_run(label, &self.sample_ids, runs))
        })
    }

    fn call<'a>(
        &'a self,
        label: &'a str,
        system: &'a str,
        user: &'a str,
    ) -> BoxFuture<'a, Result<String>> {
        self.engines[0].call(label, system, user)
    }

    fn edit<'a>(
        &'a self,
        label: &'a str,
        system: &'a str,
        mission: &'a str,
        files: &'a BTreeMap<String, String>,
        current: &'a Tree,
    ) -> BoxFuture<'a, Result<(Tree, String)>> {
        self.engines[0].edit(label, system, mission, files, current)
    }

    fn inspect<'a>(
        &'a self,
        label: &'a str,
        system: &'a str,
        mission: &'a str,
        files: &'a BTreeMap<String, String>,
    ) -> BoxFuture<'a, Result<String>> {
        self.engines[0].inspect(label, system, mission, files)
    }
}

fn fit_task(sample_ids: &[String], tasks: &[String]) -> String {
    let mut task = "Fit one harness across every train sample below. Candidate evidence is aggregated per sample. Expected outputs are deliberately withheld.\n".to_string();
    for (sample_id, input) in sample_ids.iter().zip(tasks) {
        task.push_str(&format!("\n# TRAIN SAMPLE {sample_id}\n{input}\n"));
    }
    task
}

fn aggregate_validation(
    chosen: &str,
    base: &Tree,
    champion: &Tree,
    requested_runs: usize,
    samples: &[SampleValidation],
) -> ValidationReport {
    let mut pairs = vec![];
    let mut warnings = vec![];
    for sample in samples {
        warnings.extend(
            sample
                .report
                .warnings
                .iter()
                .map(|warning| format!("{}: {warning}", sample.sample_id)),
        );
        for pair in &sample.report.pairs {
            let mut pair = pair.clone();
            pair.index = pairs.len() + 1;
            pair.base.label = format!("{}/{}", sample.sample_id, pair.base.label);
            pair.champion.label = format!("{}/{}", sample.sample_id, pair.champion.label);
            pairs.push(pair);
        }
    }
    let wins = pairs
        .iter()
        .filter(|pair| pair.verdict == Some(PairVerdict::Champion))
        .count();
    let losses = pairs
        .iter()
        .filter(|pair| pair.verdict == Some(PairVerdict::Base))
        .count();
    let ties = pairs
        .iter()
        .filter(|pair| pair.verdict == Some(PairVerdict::Tie))
        .count();
    let unresolved = pairs
        .iter()
        .any(|pair| pair.verdict.is_none() || pair.verdict == Some(PairVerdict::Inconclusive));
    let (status, reason) = if samples
        .iter()
        .all(|sample| sample.report.status == ValidationStatus::NotRun)
    {
        (
            ValidationStatus::NotRun,
            "Additional holdout validation was disabled.".into(),
        )
    } else if samples
        .iter()
        .all(|sample| sample.report.status == ValidationStatus::Unchanged)
    {
        (
            ValidationStatus::Unchanged,
            "Champion is identical to Base; holdout rollouts were not needed.".into(),
        )
    } else if unresolved {
        (
            ValidationStatus::Inconclusive,
            "Holdout comparisons were inconclusive.".into(),
        )
    } else if wins > 0 && losses == 0 {
        (ValidationStatus::ImprovementObserved, "Champion outperformed Base on the holdout aggregate; improvement is observed, not proven.".into())
    } else if losses > 0 && wins == 0 {
        (ValidationStatus::RegressionObserved, "Base outperformed Champion on the holdout aggregate; regression is observed, not proven.".into())
    } else if wins == 0 && losses == 0 && ties > 0 {
        (
            ValidationStatus::NoObservedDifference,
            "No difference was observed across holdout comparisons.".into(),
        )
    } else {
        (
            ValidationStatus::Inconclusive,
            "Holdout samples produced mixed wins and losses.".into(),
        )
    };
    ValidationReport {
        status,
        champion: chosen.into(),
        base_tree: harness::fingerprint(base),
        champion_tree: harness::fingerprint(champion),
        requested_runs,
        rollout_count: samples
            .iter()
            .map(|sample| sample.report.rollout_count)
            .sum(),
        wins,
        losses,
        ties,
        pairs,
        reason,
        warnings,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn execute(
    app: &App,
    job: &JobRecord,
    base: Tree,
    proposer: Settings,
    proposer_agent: Settings,
    proposer_provider: crate::provider::Provider,
    legacy_external: bool,
) -> Result<()> {
    if !job.results.is_empty() {
        return Ok(());
    }
    let spec = job
        .fit
        .as_ref()
        .context("Fit job has no split specification")?;
    let project = app
        .projects
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|project| project.id == job.project_id)
        .cloned()
        .context("Project not found")?;
    let scratch = std::env::temp_dir()
        .join("allpaka-harness")
        .join(&job.id)
        .join("fit");
    let workspace = WorkspaceSnapshot::capture(&project, &scratch.join("snapshot"))?;
    let make_engine = |index: usize| -> Result<(StudioEngine, String)> {
        let task = job.tasks[index].clone();
        let sample_id = job.sample_ids[index]
            .clone()
            .context("Fit sample has no ID")?;
        let namespace = cache_namespace(
            &task,
            &job.executor,
            &proposer.provider,
            &proposer.model,
            job.request.external.as_ref(),
            job.request.policy(),
            &workspace.fingerprint,
            Some(&sample_id),
        )?;
        let engine = StudioEngine {
            app: app.clone(),
            executor: job.executor.clone(),
            proposer: proposer.clone(),
            proposer_agent: proposer_agent.clone(),
            proposer_provider: proposer_provider.clone(),
            project: project.clone(),
            workspace: workspace.clone(),
            task,
            scratch: scratch.join(&sample_id),
            external: job.request.external.clone(),
            execution: job.request.policy(),
            rollout_timeout: std::time::Duration::from_secs(15 * 60),
        };
        Ok((engine, namespace))
    };
    let mut train_engines = vec![];
    let mut train_ids = vec![];
    let mut train_tasks = vec![];
    let mut train_namespaces = vec![];
    for &index in &spec.train {
        let (engine, namespace) = make_engine(index)?;
        train_engines.push(engine);
        train_ids.push(job.sample_ids[index].clone().unwrap_or_default());
        train_tasks.push(job.tasks[index].clone());
        train_namespaces.push(namespace);
    }
    let fit_engine = FitEngine {
        sample_ids: train_ids.clone(),
        engines: train_engines,
        rollout_gate: std::sync::Arc::new(tokio::sync::Semaphore::new(2)),
    };
    let task = fit_task(&train_ids, &train_tasks);
    let data = app.data.clone();
    let job_id = job.id.clone();
    let progress = move |event: String| {
        let _ = update_job(&data, &job_id, |job| {
            job.events.push(format!("fit train: {event}"))
        });
    };
    let library = harness_library::context_for(
        &app.data,
        &job.project_id,
        &task,
        Some(&format!("{}-fit", job.id)),
        24_000,
    )?;
    let cache_namespace = harness::fingerprint(&Tree::from([(
        "train_cache_namespaces".to_string(),
        train_namespaces.join("\n"),
    )]));
    let dir = jobs_dir(&app.data).join(&job.id).join("fit");
    let mut outcome = run(Plan {
        engine: &fit_engine,
        dir: dir.join("search"),
        k: job.request.k,
        mode: job.request.mode,
        task,
        base: base.clone(),
        cache_namespace,
        workspace_fingerprint: workspace.fingerprint.clone(),
        library,
        width: 2,
        agentic: job.request.agentic,
        rubric: job.request.rubric.clone(),
        // Holdout validation is deliberately separate from train selection.
        validation_runs: 0,
        reference: None,
        progress: &progress,
    })
    .await?;

    let mut holdout = vec![];
    for &index in &spec.holdout {
        let (engine, namespace) = make_engine(index)?;
        let sample_id = job.sample_ids[index].clone().unwrap_or_default();
        let data = app.data.clone();
        let job_id = job.id.clone();
        let progress_id = sample_id.clone();
        let progress = move |event: String| {
            let _ = update_job(&data, &job_id, |job| {
                job.events
                    .push(format!("fit holdout {progress_id}: {event}"));
            });
        };
        let plan = Plan {
            engine: &engine,
            dir: dir.join("holdout").join(&sample_id),
            k: job.request.k,
            mode: job.request.mode,
            task: job.tasks[index].clone(),
            base: base.clone(),
            cache_namespace: namespace,
            workspace_fingerprint: workspace.fingerprint.clone(),
            library: Default::default(),
            width: 2,
            agentic: job.request.agentic,
            rubric: job.request.rubric.clone(),
            validation_runs: job.request.validation.runs,
            reference: job.references[index].clone(),
            progress: &progress,
        };
        let report = validate_champion(&plan, &outcome.chosen, &outcome.tree).await?;
        holdout.push(SampleValidation { sample_id, report });
    }
    let validation = aggregate_validation(
        &outcome.chosen,
        &base,
        &outcome.tree,
        job.request.validation.runs,
        &holdout,
    );
    let validation_rollouts = validation.rollout_count;
    outcome.validation = Some(validation);
    outcome.rollouts = spec.budget.train_rollouts;
    outcome.fit = Some(FitOutcome {
        train_samples: train_ids,
        holdout,
        search_rollouts: spec.budget.train_rollouts,
        validation_rollouts,
    });
    outcome.warnings.push(format!(
        "Dataset {}@{} (sha256 {}) was split into {} train and {} holdout samples.",
        spec.dataset_id,
        spec.version,
        spec.sha256,
        spec.train.len(),
        spec.holdout.len()
    ));
    let revision = if outcome.tree != base {
        Some(
            harness::save_job_revision(
                &app.data,
                &job.project_id,
                &outcome.tree,
                job.id.clone(),
                job.base_revision.clone(),
                &format!(
                    "harness dataset fit {}@{}: {} (train={}, holdout={})",
                    spec.dataset_id,
                    spec.version,
                    outcome.chosen,
                    spec.train.len(),
                    spec.holdout.len()
                ),
            )?
            .id,
        )
    } else {
        None
    };
    let library_entry = match &outcome.reflection {
        Some(reflection) => harness_library::add(
            &app.data,
            &job.project_id,
            &format!("{}-fit", job.id),
            &outcome.tree,
            reflection,
            harness_library::LessonSelection {
                chosen: &outcome.chosen,
                why: &outcome.selection_why,
            },
            outcome.validation.as_ref(),
        )?,
        None => None,
    };
    update_job(&app.data, &job.id, |current| {
        current.events.push(format!(
            "fit chosen {} ({}); holdout rollouts={validation_rollouts}",
            outcome.chosen, outcome.chosen_kind
        ));
        current.results.push(TaskResult {
            index: 0,
            task: format!("dataset fit {}@{}", spec.dataset_id, spec.version),
            outcome,
            revision,
            library_entry,
        });
        current.warnings = stream_warnings(&current.results, legacy_external);
    })?;
    let _ = std::fs::remove_dir_all(&scratch);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_deterministic_and_has_holdout() {
        let ids: Vec<Option<String>> = (0..5)
            .map(|index| Some(format!("sample-{index}")))
            .collect();
        let (train, holdout, budget) = split_samples(&ids, "dataset-sha", 2, 2).unwrap();
        assert_eq!(train.len(), 4);
        assert_eq!(holdout.len(), 1);
        assert_eq!(budget.train_rollouts, 32);
        assert_eq!(budget.holdout_rollouts, 4);
        assert_eq!(split_samples(&ids, "dataset-sha", 2, 2).unwrap().0, train);
        assert_ne!(split_samples(&ids, "other-sha", 2, 2).unwrap().1, holdout);
    }

    #[test]
    fn aggregate_run_requires_every_train_sample_and_keeps_them_separate() {
        let run = |label: &str, delivered: bool| RunView {
            label: label.into(),
            delivered,
            outcome: "Complete".into(),
            answer: format!("answer-{label}"),
            ..RunView::default()
        };
        let aggregate = aggregate_run(
            "agg1",
            &["a".into(), "b".into()],
            vec![run("agg1", true), run("agg1", false)],
        );
        assert!(!aggregate.delivered);
        assert!(aggregate.answer.contains("answer-agg1"));
        assert!(aggregate.answer.contains("Sample a"));
        assert!(aggregate.answer.contains("Sample b"));
        assert_eq!(aggregate.error_class.as_deref(), Some("partial_delivery"));
    }
}
