//! Harnessing-level recursion: a per-project library of chosen harnesses
//! and the lessons the reflector drew from each refinement job.
//!
//! ```text
//! <data>/harness/library/<project>/INDEX.md
//! <data>/harness/library/<project>/entries/<job>/harness.json
//! <data>/harness/library/<project>/entries/<job>/EXPERIENCE.md
//! <data>/harness/library/<project>/entries/<job>/entry.json
//! ```
//!
//! An entry is kept only when the reflection names a cue, a lesson and the
//! evidence behind it. Later jobs receive at most three relevant, validated
//! and enabled lessons, with full evidence files available on demand; a job
//! never sees its own entry.

use crate::{harness, harness::Tree, ApiResult, App};
use anyhow::{bail, Context, Result};
use axum::{
    extract::{Query, State},
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LessonStatus {
    #[default]
    Unvalidated,
    ImprovementObserved,
    Questioned,
    Superseded,
}

fn default_enabled() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Entry {
    pub job_id: String,
    pub created_ms: u64,
    pub chosen: String,
    pub cue: String,
    pub lesson: String,
    pub evidence: String,
    pub confidence: String,
    pub skills: usize,
    pub scripts: usize,
    pub always_on_chars: usize,
    #[serde(default)]
    pub status: LessonStatus,
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub regression_count: usize,
    #[serde(default)]
    pub superseded_by: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct LibraryContext {
    pub text: String,
    /// Read-on-demand evidence, rooted at `library/` in proposer context.
    pub files: std::collections::BTreeMap<String, String>,
}

impl LibraryContext {
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }
}

fn root(data: &Path, project: &str) -> Result<PathBuf> {
    if project.is_empty()
        || project.len() > 80
        || !project
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!("Invalid project ID");
    }
    Ok(data.join("harness/library").join(project))
}

fn field(value: &Value, key: &str) -> String {
    value[key].as_str().unwrap_or("").trim().to_string()
}
pub fn has_experience(reflection: &Value) -> bool {
    let e = &reflection["experience"];
    e.is_object()
        && ["cue", "lesson", "evidence"]
            .iter()
            .all(|k| !field(e, k).is_empty())
}

fn experience_md(entry: &Entry, reflection: &Value, why: &str) -> String {
    let mut out = format!(
        "# Experience from harness job {}\n\nChosen: {}\n\n## Why this was chosen\n{}\n\n## What each edit did\n",
        entry.job_id,
        entry.chosen,
        if why.trim().is_empty() {
            "(no reason recorded)"
        } else {
            why.trim()
        }
    );
    for row in reflection["edits"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "- {} [{}]: {}; observed: {}; carried by {}\n",
            field(row, "component"),
            field(row, "verdict"),
            field(row, "change"),
            field(row, "observed"),
            field(row, "candidates"),
        ));
    }
    out.push_str(&format!(
        "\n## Transferable lesson\n- **cue**: {}\n- **lesson**: {}\n- **evidence**: {}\n- **confidence**: {}\n",
        entry.cue, entry.lesson, entry.evidence, entry.confidence
    ));
    out
}

pub struct LessonSelection<'a> {
    pub chosen: &'a str,
    pub why: &'a str,
}

/// Store the chosen harness and its lesson. Only a fresh, observed holdout
/// improvement makes a lesson eligible for later proposer contexts.
pub fn add(
    data: &Path,
    project: &str,
    job_id: &str,
    tree: &Tree,
    reflection: &Value,
    selection: LessonSelection<'_>,
    validation: Option<&crate::harness_refine::ValidationReport>,
) -> Result<Option<String>> {
    if !has_experience(reflection) {
        return Ok(None);
    }
    let e = &reflection["experience"];
    let clip = |s: String| s.chars().take(2000).collect::<String>();
    let entry = Entry {
        job_id: job_id.into(),
        created_ms: harness::now_ms(),
        chosen: selection.chosen.into(),
        cue: clip(field(e, "cue")),
        lesson: clip(field(e, "lesson")),
        evidence: clip(field(e, "evidence")),
        confidence: clip(field(e, "confidence")),
        skills: harness::skills(tree).len(),
        scripts: harness::scripts(tree).len(),
        always_on_chars: harness::always_on_chars(tree),
        status: if validation.is_some_and(|report| {
            report.status == crate::harness_refine::ValidationStatus::ImprovementObserved
        }) {
            LessonStatus::ImprovementObserved
        } else {
            LessonStatus::Unvalidated
        },
        enabled: true,
        regression_count: 0,
        superseded_by: None,
    };
    let dir = root(data, project)?.join("entries").join(job_id);
    std::fs::create_dir_all(&dir)?;
    crate::harness_refine::write_json(&dir.join("harness.json"), tree)?;
    std::fs::write(
        dir.join("EXPERIENCE.md"),
        experience_md(&entry, reflection, selection.why),
    )?;
    crate::harness_refine::write_json(&dir.join("entry.json"), &entry)?;
    if validation.is_some_and(|report| {
        report.status == crate::harness_refine::ValidationStatus::RegressionObserved
    }) {
        question_matching_entries(data, project, &entry.cue, job_id)?;
    }
    rebuild_index(data, project)?;
    Ok(Some(job_id.into()))
}

fn cue_key(cue: &str) -> String {
    cue.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn question_matching_entries(
    data: &Path,
    project: &str,
    cue: &str,
    regression_job: &str,
) -> Result<()> {
    for mut previous in entries(data, project)? {
        if previous.job_id == regression_job
            || cue_key(&previous.cue) != cue_key(cue)
            || !matches!(
                previous.status,
                LessonStatus::ImprovementObserved | LessonStatus::Questioned
            )
        {
            continue;
        }
        previous.regression_count += 1;
        if previous.regression_count == 1 {
            previous.status = LessonStatus::Questioned;
        } else {
            previous.status = LessonStatus::Superseded;
            previous.superseded_by = Some(regression_job.into());
        }
        crate::harness_refine::write_json(
            &root(data, project)?
                .join("entries")
                .join(&previous.job_id)
                .join("entry.json"),
            &previous,
        )?;
    }
    Ok(())
}

pub fn entries(data: &Path, project: &str) -> Result<Vec<Entry>> {
    let mut list = vec![];
    let Ok(dirs) = std::fs::read_dir(root(data, project)?.join("entries")) else {
        return Ok(list);
    };
    for dir in dirs.flatten() {
        if let Ok(bytes) = std::fs::read(dir.path().join("entry.json")) {
            if let Ok(entry) = serde_json::from_slice::<Entry>(&bytes) {
                list.push(entry);
            }
        }
    }
    list.sort_by_key(|e| e.created_ms);
    Ok(list)
}

pub fn rebuild_index(data: &Path, project: &str) -> Result<()> {
    let mut out = "# Harness library\n\nOne line per refinement job: the stored harness, its size, validation state, and the situation its lesson applies to.\n\n".to_string();
    for e in entries(data, project)? {
        out.push_str(&format!(
            "- entries/{}/ — {} skills, {} scripts, {} always-on chars — status: {:?}, enabled: {} — cue: {}\n",
            e.job_id, e.skills, e.scripts, e.always_on_chars, e.status, e.enabled, e.cue
        ));
    }
    let dir = root(data, project)?;
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("INDEX.md"), out)?;
    Ok(())
}

fn words(text: &str) -> std::collections::BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() > 3)
        .map(str::to_lowercase)
        .collect()
}

/// Return at most three relevant, enabled and independently validated lessons.
/// Complete evidence stays in read-on-demand files instead of being inlined.
pub fn context_for(
    data: &Path,
    project: &str,
    task: &str,
    exclude_job: Option<&str>,
    budget: usize,
) -> Result<LibraryContext> {
    let task_words = words(task);
    let mut ranked: Vec<(usize, Entry)> = entries(data, project)?
        .into_iter()
        .filter(|entry| {
            entry.enabled
                && entry.status == LessonStatus::ImprovementObserved
                && Some(entry.job_id.as_str()) != exclude_job
        })
        .map(|entry| {
            let shared = words(&format!("{} {}", entry.cue, entry.lesson))
                .intersection(&task_words)
                .count();
            (shared, entry)
        })
        .filter(|(shared, _)| *shared > 0)
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(b.1.created_ms.cmp(&a.1.created_ms))
            .then_with(|| a.1.job_id.cmp(&b.1.job_id))
    });
    let base = root(data, project)?;
    let mut context = LibraryContext::default();
    for (_, entry) in ranked.into_iter().take(3) {
        let relative = format!("library/entries/{}", entry.job_id);
        let dir = base.join("entries").join(&entry.job_id);
        let experience = std::fs::read_to_string(dir.join("EXPERIENCE.md")).ok();
        let harness = std::fs::read_to_string(dir.join("harness.json")).ok();
        let mut references = vec![];
        if experience.is_some() {
            references.push(format!("`{relative}/EXPERIENCE.md`"));
        }
        if harness.is_some() {
            references.push(format!("`{relative}/harness.json`"));
        }
        let block = format!(
            "## {}\n- Validated lesson: {}\n- Observed evidence: {}\n- Complete evidence: {}\n\n",
            entry.cue,
            entry.lesson,
            entry.evidence,
            if references.is_empty() {
                "(files unavailable)".into()
            } else {
                references.join(", ")
            }
        );
        let header = "# Validated lessons from earlier harness jobs\n\n";
        let needed = block.len() + usize::from(context.text.is_empty()) * header.len();
        if context.text.len() + needed > budget {
            continue;
        }
        if context.text.is_empty() {
            context.text.push_str(header);
        }
        context.text.push_str(&block);
        if let Some(experience) = experience {
            context
                .files
                .insert(format!("{relative}/EXPERIENCE.md"), experience);
        }
        if let Some(harness) = harness {
            context
                .files
                .insert(format!("{relative}/harness.json"), harness);
        }
    }
    Ok(context)
}

#[derive(Deserialize)]
pub(crate) struct ProjectQuery {
    project_id: String,
}
pub(crate) async fn list_api(
    State(app): State<App>,
    Query(q): Query<ProjectQuery>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        let list = entries(&app.data, &q.project_id).map_err(crate::bad_request)?;
        let base = root(&app.data, &q.project_id).map_err(crate::bad_request)?;
        let entries: Vec<Value> = list
            .iter()
            .rev()
            .map(|e| {
                json!({
                    "entry": e,
                    "experience": std::fs::read_to_string(base.join("entries").join(&e.job_id).join("EXPERIENCE.md")).unwrap_or_default(),
                })
            })
            .collect();
        Ok(Json(json!({"entries": entries})))
    })
    .await
}

fn set_enabled(data: &Path, project: &str, entry_id: &str, enabled: bool) -> Result<Entry> {
    if entry_id.is_empty()
        || entry_id.len() > 120
        || !entry_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
    {
        bail!("Invalid library entry ID");
    }
    let mut entry = entries(data, project)?
        .into_iter()
        .find(|entry| entry.job_id == entry_id)
        .context("Library entry not found")?;
    entry.enabled = enabled;
    crate::harness_refine::write_json(
        &root(data, project)?
            .join("entries")
            .join(entry_id)
            .join("entry.json"),
        &entry,
    )?;
    rebuild_index(data, project)?;
    Ok(entry)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct EnableRequest {
    project_id: String,
    entry_id: String,
    enabled: bool,
}

pub(crate) async fn enable_api(
    State(app): State<App>,
    Json(request): Json<EnableRequest>,
) -> ApiResult<Value> {
    crate::blocking(move || {
        let entry = set_enabled(
            &app.data,
            &request.project_id,
            &request.entry_id,
            request.enabled,
        )
        .map_err(crate::bad_request)?;
        Ok(Json(json!({"entry": entry})))
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness_refine::{ValidationReport, ValidationStatus};

    fn reflection(cue: &str) -> Value {
        json!({"edits":[{"component":"skills/cite","candidates":"inv1","change":"added a citation skill","observed":"inv1 quoted paths","verdict":"helped"}],
               "experience":{"cue":cue,"lesson":"add a skill that quotes file paths","evidence":"inv1 vs base1","confidence":"medium"}})
    }

    fn report(status: ValidationStatus) -> ValidationReport {
        ValidationReport {
            status,
            champion: "agg1".into(),
            base_tree: "base".into(),
            champion_tree: "champion".into(),
            requested_runs: 1,
            rollout_count: 2,
            wins: usize::from(status == ValidationStatus::ImprovementObserved),
            losses: usize::from(status == ValidationStatus::RegressionObserved),
            ties: 0,
            pairs: vec![],
            reason: "test".into(),
            warnings: vec![],
        }
    }

    fn data_dir(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "allpaka-library-{name}-{}",
            crate::evaluation::new_id()
        ))
    }

    #[test]
    fn only_relevant_validated_enabled_lessons_enter_context() {
        let data = data_dir("context");
        let tree = Tree::from([("system.md".to_string(), "Be exact.".to_string())]);
        let improvement = report(ValidationStatus::ImprovementObserved);
        assert!(!has_experience(&json!({"edits":[],"experience":null})));
        assert_eq!(
            add(
                &data,
                "p",
                "none",
                &tree,
                &json!({"experience":null}),
                LessonSelection {
                    chosen: "agg1",
                    why: "",
                },
                None
            )
            .unwrap(),
            None
        );
        for (id, cue) in [
            ("a1", "summarising a repository layout"),
            ("b2", "fixing failing database migrations"),
        ] {
            add(
                &data,
                "p",
                id,
                &tree,
                &reflection(cue),
                LessonSelection {
                    chosen: "agg1",
                    why: "",
                },
                Some(&improvement),
            )
            .unwrap();
        }
        add(
            &data,
            "p",
            "unvalidated",
            &tree,
            &reflection("database migrations"),
            LessonSelection {
                chosen: "agg1",
                why: "",
            },
            None,
        )
        .unwrap();
        add(
            &data,
            "p",
            "irrelevant",
            &tree,
            &reflection("cooking seasonal vegetables"),
            LessonSelection {
                chosen: "agg1",
                why: "",
            },
            Some(&improvement),
        )
        .unwrap();

        let context = context_for(
            &data,
            "p",
            "Summarising repository database migrations",
            None,
            100_000,
        )
        .unwrap();
        let database = context.text.find("fixing failing database").unwrap();
        let repository = context.text.find("summarising a repository").unwrap();
        assert!(
            database < repository,
            "the most overlapping lesson comes first"
        );
        assert!(!context.text.contains("cooking seasonal"));
        assert!(!context.text.contains("## unvalidated"));
        assert!(!context.text.contains("Be exact."), "trees are not inlined");
        assert!(context
            .files
            .contains_key("library/entries/b2/harness.json"));
        assert!(context
            .files
            .contains_key("library/entries/b2/EXPERIENCE.md"));
        assert!(
            !context_for(&data, "p", "database migrations", Some("b2"), 100_000)
                .unwrap()
                .text
                .contains("## unvalidated")
        );

        set_enabled(&data, "p", "b2", false).unwrap();
        assert!(
            !context_for(&data, "p", "database migrations", None, 100_000)
                .unwrap()
                .text
                .contains("fixing failing database")
        );
        assert!(
            context_for(&data, "other", "database migrations", None, 1000)
                .unwrap()
                .is_empty()
        );
        assert!(root(&data, "../x").is_err());
        std::fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn regression_questions_then_supersedes_a_validated_lesson() {
        let data = data_dir("regression");
        let tree = Tree::from([("system.md".to_string(), "Be exact.".to_string())]);
        let cue = "fixing failing database migrations";
        add(
            &data,
            "p",
            "original",
            &tree,
            &reflection(cue),
            LessonSelection {
                chosen: "agg1",
                why: "",
            },
            Some(&report(ValidationStatus::ImprovementObserved)),
        )
        .unwrap();
        for id in ["regression-1", "regression-2"] {
            add(
                &data,
                "p",
                id,
                &tree,
                &reflection(cue),
                LessonSelection {
                    chosen: "agg1",
                    why: "",
                },
                Some(&report(ValidationStatus::RegressionObserved)),
            )
            .unwrap();
        }
        let list = entries(&data, "p").unwrap();
        let original = list
            .iter()
            .find(|entry| entry.job_id == "original")
            .unwrap();
        assert_eq!(original.status, LessonStatus::Superseded);
        assert_eq!(original.regression_count, 2);
        assert_eq!(original.superseded_by.as_deref(), Some("regression-2"));
        assert!(list
            .iter()
            .filter(|entry| entry.job_id.starts_with("regression-"))
            .all(|entry| entry.status == LessonStatus::Unvalidated));
        assert!(
            context_for(&data, "p", "database migrations", None, 100_000)
                .unwrap()
                .is_empty()
        );
        std::fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn context_is_capped_at_three_and_legacy_entries_are_unvalidated() {
        let data = data_dir("cap");
        let tree = Tree::from([("system.md".to_string(), "Be exact.".to_string())]);
        for index in 0..5 {
            add(
                &data,
                "p",
                &format!("entry-{index}"),
                &tree,
                &reflection("fixing database migrations"),
                LessonSelection {
                    chosen: "agg1",
                    why: "",
                },
                Some(&report(ValidationStatus::ImprovementObserved)),
            )
            .unwrap();
        }
        let context = context_for(&data, "p", "database migrations", None, 100_000).unwrap();
        assert_eq!(context.text.matches("\n## ").count(), 3);
        assert_eq!(context.files.len(), 6);

        let legacy: Entry = serde_json::from_value(json!({
            "job_id":"legacy","created_ms":1,"chosen":"agg1","cue":"database",
            "lesson":"lesson","evidence":"evidence","confidence":"low",
            "skills":0,"scripts":0,"always_on_chars":0
        }))
        .unwrap();
        assert_eq!(legacy.status, LessonStatus::Unvalidated);
        assert!(legacy.enabled);
        assert_eq!(legacy.regression_count, 0);
        std::fs::remove_dir_all(data).unwrap();
    }
}
