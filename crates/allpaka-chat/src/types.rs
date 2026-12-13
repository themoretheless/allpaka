use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Chat,
    Plan,
    Auto,
    Goal,
    Swarm,
}

impl Mode {
    pub fn is_read_only(self) -> bool {
        matches!(self, Self::Chat | Self::Plan | Self::Swarm)
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum HistoryFolder {
    #[default]
    Active,
    Archived,
    Trash,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verbosity {
    Brief,
    #[default]
    Normal,
    Detailed,
    Maximum,
}
impl Verbosity {
    pub fn instruction(self) -> &'static str {
        match self {
            Self::Brief => "Response detail: brief. Give the essential answer without unnecessary explanation.",
            Self::Normal => "Response detail: normal. Include the explanation needed to understand the answer.",
            Self::Detailed => "Response detail: detailed. Explain relevant steps, reasons and examples.",
            Self::Maximum => "Response detail: maximum. Give a thorough structured answer with relevant reasoning, examples, alternatives and limitations. Avoid repetition and filler.",
        }
    }
}

/// One swarm participant: its own persona, provider and model.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct SwarmMember {
    /// Short name used for citations and the UI, e.g. `safety`.
    #[serde(default)]
    pub label: String,
    /// Persona and angle this member is responsible for.
    #[serde(default)]
    pub role: String,
    pub provider: String,
    pub model: String,
    /// Worker Studio URL, empty for local execution.
    #[serde(default)]
    pub worker: String,
    /// A named computer whose approved connection may currently be offline.
    /// A name without a route is never permission to run the agent locally.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub worker_name: String,
    #[serde(default)]
    pub worker_project: String,
    /// A text-only model gets the task and role without workspace tools.
    #[serde(default)]
    pub model_only: bool,
}

impl SwarmMember {
    pub fn inference_only(&self) -> bool {
        self.model_only
            || (!self.worker.is_empty()
                && reqwest::Url::parse(&self.worker).ok().is_some_and(|url| {
                    url.host_str()
                        .is_some_and(|host| host.ends_with(".joined.allpaka.invalid"))
                }))
    }
}

/// Where the session's turn loop stands. The wire names are the lowercase
/// words `web/app.js` compares against, so they are part of the API: renaming a
/// variant renames the JSON.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SessionStatus {
    #[default]
    Idle,
    Running,
    Paused,
    Error,
}

/// Where one swarm member's report stands, inside one wave.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum MemberStatus {
    #[default]
    Queued,
    Running,
    Done,
    Cancelled,
    Error,
}

impl MemberStatus {
    /// Reports a stopped wave has to account for. Both sides used to spell this
    /// `status == "queued" || status.starts_with("running")`, where the prefix
    /// test guarded against a suffixed status no writer ever produced - the
    /// enum makes the set of shapes the writers can build explicit instead.
    pub fn unfinished(self) -> bool {
        matches!(self, Self::Queued | Self::Running)
    }
}

/// One agent's report inside a swarm turn. Stored with the assistant message
/// so the transcript stays a single message with expandable per-agent sections.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct SwarmReport {
    pub label: String,
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub worker: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub worker_name: String,
    #[serde(default)]
    pub worker_project: String,
    #[serde(default)]
    pub model_only: bool,
    #[serde(default = "default_swarm_rounds")]
    pub round: u8,
    #[serde(default)]
    pub status: MemberStatus,
    /// Tool-loop step being streamed right now. This used to ride inside
    /// `status` as `running · шаг N`, which is why both sides compared the
    /// status by prefix; the word now says only the phase.
    #[serde(default)]
    pub step: usize,
    #[serde(default)]
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// A directed message is always addressed by the coordinator. Model output is
/// plain text and can never select a worker, a provider or a tool.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum DialogueKind {
    Question,
    Answer,
    Revision,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SwarmPost {
    pub round: u8,
    pub kind: DialogueKind,
    pub from: String,
    /// None for a member's final revision to the synthesizer.
    pub to: Option<String>,
    pub status: MemberStatus,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Swarm settings: who investigates in parallel, how many waves, who merges.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SwarmConfig {
    #[serde(default)]
    pub members: Vec<SwarmMember>,
    /// Waves of member passes. Wave 2 sees the other members' wave-1 reports.
    #[serde(default = "default_swarm_rounds")]
    pub rounds: u8,
    /// After research, each participant asks a peer and answers another.
    /// Old rosters keep their original cost and data-sharing behavior.
    #[serde(default)]
    pub dialogue_rounds: u8,
    /// Empty means "use the session provider/model" for the merge pass.
    #[serde(default)]
    pub synthesis_provider: String,
    #[serde(default)]
    pub synthesis_model: String,
    /// Reuse a roster member's model and machine for the final synthesis.
    #[serde(default)]
    pub synthesis_member: String,
    /// One adversarial pass over the merged draft before it is shown.
    #[serde(default)]
    pub critic: bool,
    /// Read-only tool-loop steps allowed per member per wave.
    #[serde(default = "default_swarm_steps")]
    pub max_steps_per_member: usize,
    /// Per-member report budget handed to the synthesizer, in bytes.
    #[serde(default = "default_swarm_report_bytes")]
    pub report_bytes: usize,
}
impl Default for SwarmConfig {
    fn default() -> Self {
        Self {
            members: vec![],
            rounds: default_swarm_rounds(),
            dialogue_rounds: 0,
            synthesis_provider: String::new(),
            synthesis_model: String::new(),
            synthesis_member: String::new(),
            critic: false,
            max_steps_per_member: default_swarm_steps(),
            report_bytes: default_swarm_report_bytes(),
        }
    }
}
impl SwarmConfig {
    pub fn synthesizer(&self) -> Option<&SwarmMember> {
        self.members.iter().find(|member| {
            !self.synthesis_member.is_empty() && member.label == self.synthesis_member
        })
    }

    /// Minimum calls for a successful full roster without tool continuations.
    pub fn request_count(&self) -> usize {
        let dialogue =
            2 * usize::from(self.dialogue_rounds) + usize::from(self.dialogue_rounds > 0);
        self.members.len() * (self.rounds.max(1) as usize + dialogue) + 1 + usize::from(self.critic)
    }

    pub fn max_request_count(&self) -> usize {
        self.request_count()
            + self.members.iter().filter(|m| !m.inference_only()).count()
                * self.rounds.max(1) as usize
                * self.max_steps_per_member
    }
}
fn default_swarm_rounds() -> u8 {
    1
}
fn default_swarm_steps() -> usize {
    2
}
fn default_swarm_report_bytes() -> usize {
    6000
}

/// Explicit secondary provider/model route attempted when the active
/// provider fails or rejects due to rate/quota/upstream errors.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct FallbackRoute {
    pub provider: String,
    pub model: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Settings {
    #[serde(skip)]
    pub(crate) prepared_guardrails: Option<std::sync::Arc<crate::guardrail_policies::Prepared>>,
    #[serde(default)]
    pub guardrails: Option<crate::guardrail_policies::Selection>,
    #[serde(default)]
    pub verbosity: Verbosity,
    #[serde(default = "default_project")]
    pub project_id: String,
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default = "default_steps")]
    pub max_steps: usize,
    #[serde(default = "default_output_tokens")]
    pub max_output_tokens: u32,
    #[serde(default)]
    pub allow_writes: bool,
    #[serde(default)]
    pub swarm: SwarmConfig,
    #[serde(default = "default_auto_compact")]
    pub auto_compact: bool,
    #[serde(default = "default_compact_threshold")]
    pub compact_threshold: usize,
    #[serde(default)]
    pub json_mode: bool,
    /// Requested reasoning depth; None keeps the provider default.
    #[serde(default)]
    pub reasoning_effort: Option<Effort>,
    #[serde(default)]
    pub sandbox_mode: crate::sandbox::SandboxMode,
    #[serde(default)]
    pub approval_policy: crate::sandbox::ApprovalPolicy,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_preset: Option<String>,
    #[serde(default)]
    pub team_mode: bool,
    /// Spending limits for the whole conversation; absent means none.
    #[serde(default, skip_serializing_if = "Budget::is_unlimited")]
    pub budget: Budget,
    /// Ordered fallback provider/model routes tried when a provider call fails.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fallbacks: Vec<FallbackRoute>,
    /// When true, advertise only lightweight `list_mcp_tools` / `call_mcp_tool` instead
    /// of dumping every connected MCP tool schema into the prompt context.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mcp_on_demand: bool,
    /// Opt-in cross-session messaging (`send_session_message`) for Auto/Goal sessions.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_cross_session_messaging: bool,
    /// Remind the model to update `set_plan` every N steps when incomplete items remain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub todo_reminder_interval: Option<usize>,
    /// Optional default provider override for spawned subagents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_provider: Option<String>,
    /// Optional default model override for spawned subagents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_model: Option<String>,
    /// Automatically inject a compact structural `<repo-map>` into the system prompt.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_repo_map: bool,
    /// Run deterministic verification after edits before completing Auto/Goal turns.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto_verify: bool,
    /// Optional explicit shell verification commands (overrides auto-detected stack checks).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub verify_commands: Vec<String>,
    /// Losslessly compact stale older tool outputs in model context without touching transcript.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub micro_compact: bool,
    /// Optional fast Editor provider for post-tool edit turns (Architect/Editor routing).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_provider: Option<String>,
    /// Optional fast Editor model ID paired with `editor_provider`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub editor_model: Option<String>,
}

/// What a conversation may spend in total. A turn stops before the model
/// call that would start past a limit; nothing already received is cut.
#[derive(Clone, Copy, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Budget {
    /// Input plus output tokens, as the provider reports them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    /// Reported cost, in the provider's currency.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost: Option<f64>,
}

impl Budget {
    pub fn is_unlimited(&self) -> bool {
        self.max_tokens.is_none() && self.max_cost.is_none()
    }

    /// Why no further model call may start, if a limit has been reached.
    pub fn exhausted(&self, spent: &UsageTotal) -> Option<String> {
        if let Some(limit) = self.max_tokens {
            let used = spent.input_tokens + spent.output_tokens;
            if used >= limit {
                return Some(format!("{used} of {limit} tokens"));
            }
        }
        if let Some(limit) = self.max_cost {
            if spent.cost >= limit {
                return Some(format!("{:.6} of {limit:.6} in reported cost", spent.cost));
            }
        }
        None
    }
}

/// What a conversation has spent over every model call of its turns, where
/// `Session::usage` holds the last call only.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct UsageTotal {
    pub requests: u64,
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Sum of the costs providers reported. Calls without one add nothing
    /// here and are counted in `requests_without_cost`, so a total that looks
    /// cheap can be told from one that is incomplete.
    pub cost: f64,
    pub requests_without_cost: u64,
}

impl UsageTotal {
    pub fn is_empty(&self) -> bool {
        self.requests == 0
    }

    /// Count one model call's usage as the provider reported it. Both the
    /// OpenAI (`prompt_tokens`) and the Anthropic (`input_tokens`) spellings
    /// are read; a missing or malformed number counts as zero.
    pub fn add(&mut self, usage: &Value) {
        let tokens = |keys: [&str; 2]| {
            // Usage summed elsewhere (a Swarm member's steps) arrives as floats.
            keys.iter()
                .find_map(|key| {
                    let value = usage.get(*key)?;
                    value.as_u64().or_else(|| {
                        value
                            .as_f64()
                            .filter(|f| f.is_finite() && *f >= 0.0)
                            .map(|f| f as u64)
                    })
                })
                .unwrap_or(0)
        };
        self.requests += 1;
        self.input_tokens += tokens(["prompt_tokens", "input_tokens"]);
        self.output_tokens += tokens(["completion_tokens", "output_tokens"]);
        match usage.get("cost").and_then(Value::as_f64) {
            Some(cost) if cost.is_finite() && cost >= 0.0 => self.cost += cost,
            _ => self.requests_without_cost += 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
}
impl Effort {
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::Low => "low",
            Effort::Medium => "medium",
            Effort::High => "high",
        }
    }
    /// Anthropic extended-thinking budget for this effort level.
    pub fn thinking_budget(self) -> u32 {
        match self {
            Effort::Low => 2048,
            Effort::Medium => 8192,
            Effort::High => 24576,
        }
    }
}
fn default_auto_compact() -> bool {
    true
}
fn default_compact_threshold() -> usize {
    24000
}
fn default_project() -> String {
    "default".into()
}
fn default_output_tokens() -> u32 {
    8192
}
fn default_steps() -> usize {
    12
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct Message {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub truncated: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub incomplete_tool_calls: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_details: Vec<Value>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<crate::context::Image>,
    /// Per-agent reports of a Swarm-mode turn. Never sent to a provider.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub swarm: Vec<SwarmReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub swarm_dialogue: Vec<SwarmPost>,
    /// A single-member retry replaces one report without replaying the team.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub dialogue_superseded: bool,
    /// Imported reports are evidence, never executable worker routes.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub imported_reports: bool,
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    /// Files attached with `@path[:START-END]`; the cited text is in `content`.
    /// Local transcript data, never a wire field.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    /// How much of the `@` attachment budget this message used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_budget: Option<ContextBudget>,
}

/// Provenance of attached or retrieved project text: `root`/`path` plus the
/// inclusive 1-based line range actually served.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct Citation {
    pub root: String,
    pub path: String,
    pub start_line: usize,
    pub end_line: usize,
    pub bytes: usize,
    #[serde(default)]
    pub truncated: bool,
}

/// Usage of the per-message `@` attachment budget.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
pub struct ContextBudget {
    pub used_bytes: usize,
    pub limit_bytes: usize,
    pub per_file_bytes: usize,
    pub per_file_lines: usize,
    pub files: usize,
    #[serde(default)]
    pub truncated: bool,
}
impl Message {
    pub(crate) fn stop_dialogue(&mut self, reason: &str) {
        for post in &mut self.swarm_dialogue {
            if post.status.unfinished() {
                post.status = MemberStatus::Cancelled;
                post.error = Some(reason.into());
            }
        }
    }

    pub fn text(role: &str, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Pending {
    #[serde(default)]
    pub(crate) continuation: bool,
    #[serde(default)]
    pub images: Vec<crate::context::Image>,
    pub text: String,
    pub settings: Settings,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citations: Vec<Citation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_budget: Option<ContextBudget>,
}

/// Milestone status in a session's durable plan. The wire names match the
/// `set_plan` JSON schema and `web/app.js` comparisons (`pending`, `in_progress`, `completed`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlanItem {
    #[serde(default)]
    pub id: String,
    pub title: String,
    pub status: PlanStatus,
    #[serde(default)]
    pub acceptance: Vec<String>,
    #[serde(default)]
    pub evidence: Vec<String>,
}
/// What one file write by an agent tool changed, so it can be undone.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct FileCheckpoint {
    /// Absolute path the tool wrote.
    pub path: String,
    /// The file's text before the write; `None` when the tool created it.
    pub before: Option<String>,
    /// SHA-256 of what the tool wrote. Undo restores `before` only while the
    /// file still has exactly these bytes.
    pub after_sha256: String,
    pub tool: String,
    pub recorded_ms: u64,
}

/// How many file writes a conversation keeps for undo; older ones drop off.
pub const FILE_CHECKPOINTS_KEPT: usize = 50;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PlanCheckpoint {
    #[serde(default)]
    pub goal_origin: Option<GoalOrigin>,
    #[serde(default)]
    pub goal_id: Option<String>,
    pub revision: u64,
    pub recorded_ms: u64,
    pub source: String,
    pub steps: Vec<PlanItem>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GoalOrigin {
    pub id: String,
    pub message_index: usize,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Session {
    #[serde(default)]
    pub goal: Option<GoalOrigin>,
    #[serde(skip)]
    pub(crate) background_continuation_epoch: u64,
    pub id: String,
    #[serde(default)]
    pub folder: HistoryFolder,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent: Option<BranchOrigin>,
    #[serde(default)]
    pub compaction: Option<Compaction>,
    pub title: String,
    pub messages: Vec<Message>,
    /// Imported history is inert. Mark the immutable prefix on the session so
    /// that ordinary report messages round-trip without changing their data.
    #[serde(default)]
    pub imported_messages: usize,
    #[serde(default)]
    pub bookmarks: Vec<Bookmark>,
    pub settings: Settings,
    pub status: SessionStatus,
    pub queue: Vec<Pending>,
    pub steering: Vec<String>,
    pub plan: Vec<PlanItem>,
    #[serde(default)]
    pub plan_revision: u64,
    #[serde(default)]
    pub plan_checkpoints: Vec<PlanCheckpoint>,
    /// Agent file writes, newest last, for undo.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_checkpoints: Vec<FileCheckpoint>,
    pub error: Option<String>,
    #[serde(default)]
    pub notice: Option<String>,
    pub step: usize,
    pub usage: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_approval: Option<crate::interaction::PendingApproval>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_question: Option<crate::interaction::PendingQuestion>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_dir: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scheduled_origin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forge_pr: Option<crate::forge::ForgePrState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub team_tasks: Vec<crate::agent_team::TeamTask>,
    /// Everything the conversation's turns have spent; see [`UsageTotal`].
    #[serde(default, skip_serializing_if = "UsageTotal::is_empty")]
    pub usage_total: UsageTotal,
    /// Marked true when a turn finishes while the user has not yet acknowledged it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unread: bool,
    /// Previous project/working_dir saved when entering an isolated worktree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_return: Option<WorktreeReturn>,
    /// Currently running bridged tool inside `run_code`, cleared once finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_ptc_subcall: Option<ActivePtcSubcall>,
    /// Latest deterministic verification report (`verify_project` / `POST /verify`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_verification: Option<crate::verify::VerificationReport>,
    /// Set for headless runs (subagents, harness probes): never written to
    /// disk and resolved against its own project and harness.
    #[serde(skip)]
    pub(crate) ephemeral: Option<std::sync::Arc<crate::Ephemeral>>,
}
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct WorktreeReturn {
    pub previous_project_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_working_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree_project_id: Option<String>,
    pub worktree_path: String,
    pub slug: String,
}
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ActivePtcSubcall {
    pub tool: String,
    pub call_index: usize,
    pub started_ms: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Bookmark {
    pub message_index: usize,
    pub label: String,
    pub created_ms: u64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Compaction {
    pub summary: String,
    pub through: usize,
    pub provider: String,
    pub model: String,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BranchOrigin {
    pub session_id: String,
    pub message_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}
impl Session {
    pub fn new(id: String, settings: Settings) -> Self {
        Self {
            goal: None,
            background_continuation_epoch: 0,
            id,
            folder: HistoryFolder::default(),
            parent: None,
            compaction: None,
            title: "Новый чат".into(),
            messages: vec![],
            imported_messages: 0,
            bookmarks: vec![],
            settings,
            status: SessionStatus::Idle,
            queue: vec![],
            steering: vec![],
            plan: vec![],
            plan_revision: 0,
            plan_checkpoints: vec![],
            file_checkpoints: vec![],
            error: None,
            notice: None,
            step: 0,
            usage: Value::Null,
            pending_approval: None,
            pending_question: None,
            working_dir: None,
            scheduled_origin: false,
            forge_pr: None,
            team_tasks: Vec::new(),
            usage_total: UsageTotal::default(),
            unread: false,
            worktree_return: None,
            active_ptc_subcall: None,
            last_verification: None,
            ephemeral: None,
        }
    }
    // Every emitted tool call must have a result, including interrupted batches.
    pub fn close_pending_tools(&mut self) {
        let calls: Vec<String> = self
            .messages
            .iter()
            .flat_map(|m| m.tool_calls.iter())
            .filter_map(|c| c["id"].as_str().map(str::to_owned))
            .collect();
        for id in calls {
            if !self
                .messages
                .iter()
                .any(|m| m.tool_call_id.as_ref() == Some(&id))
            {
                self.messages.push(Message {
                    role: "tool".into(),
                    content: "Tool cancelled before completion.".into(),
                    tool_call_id: Some(id),
                    ..Message::default()
                });
            }
        }
    }
}

#[cfg(test)]
mod status_wire_tests {
    use super::{MemberStatus, PlanStatus, SessionStatus};
    use serde_json::json;

    /// `web/app.js` compares these words as strings, and `/history/export`
    /// round-trips them through `/history/import`, so the JSON spelling is the
    /// contract - not the Rust names.
    #[test]
    fn status_words_match_what_the_ui_compares() {
        for (value, word) in [
            (SessionStatus::Idle, "idle"),
            (SessionStatus::Running, "running"),
            (SessionStatus::Paused, "paused"),
            (SessionStatus::Error, "error"),
        ] {
            assert_eq!(json!(value), json!(word));
            assert_eq!(
                serde_json::from_value::<SessionStatus>(json!(word)).unwrap(),
                value
            );
        }
        for (value, word) in [
            (MemberStatus::Queued, "queued"),
            (MemberStatus::Running, "running"),
            (MemberStatus::Done, "done"),
            (MemberStatus::Cancelled, "cancelled"),
            (MemberStatus::Error, "error"),
        ] {
            assert_eq!(json!(value), json!(word));
            assert_eq!(
                serde_json::from_value::<MemberStatus>(json!(word)).unwrap(),
                value
            );
        }
        for (value, word) in [
            (PlanStatus::Pending, "pending"),
            (PlanStatus::InProgress, "in_progress"),
            (PlanStatus::Completed, "completed"),
        ] {
            assert_eq!(json!(value), json!(word));
            assert_eq!(
                serde_json::from_value::<PlanStatus>(json!(word)).unwrap(),
                value
            );
        }
    }

    #[test]
    fn a_report_with_only_the_words_the_ui_needs_still_deserializes() {
        let report: super::SwarmReport = serde_json::from_value(json!({
            "label": "safety", "provider": "local", "model": "m", "status": "running",
            "content": "…",
        }))
        .unwrap();
        assert_eq!(report.status, MemberStatus::Running);
        // The step the status used to embed is a separate field, and absent
        // means "not streaming a step", not a parse failure.
        assert_eq!(report.step, 0);
    }

    #[test]
    fn only_unfinished_reports_await_an_accounting_pass() {
        assert!(MemberStatus::Queued.unfinished());
        assert!(MemberStatus::Running.unfinished());
        assert!(!MemberStatus::Done.unfinished());
        assert!(!MemberStatus::Cancelled.unfinished());
        assert!(!MemberStatus::Error.unfinished());
    }

    #[test]
    fn the_absent_default_is_the_not_started_word() {
        // `SwarmReport.status` is `#[serde(default)]`, so this is what a report
        // with no status word reads as - it must be "not started", not "done".
        assert_eq!(MemberStatus::default(), MemberStatus::Queued);
        assert_eq!(SessionStatus::default(), SessionStatus::Idle);
        assert_eq!(PlanStatus::default(), PlanStatus::Pending);
    }
}

#[cfg(test)]
mod usage_tests {
    use super::{Budget, UsageTotal};
    use serde_json::json;

    #[test]
    fn totals_add_up_across_provider_spellings() {
        let mut total = UsageTotal::default();
        assert!(total.is_empty());
        total.add(&json!({"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.004}));
        total.add(&json!({"input_tokens": 50, "output_tokens": 5}));
        // A local model reports no usage at all; a broken one reports nonsense.
        total.add(&serde_json::Value::Null);
        total.add(&json!({"prompt_tokens": "many", "cost": -1.0}));
        total.add(&json!({"prompt_tokens": 10.0, "completion_tokens": 2.0}));
        assert_eq!(
            total,
            UsageTotal {
                requests: 5,
                input_tokens: 160,
                output_tokens: 27,
                cost: 0.004,
                requests_without_cost: 4,
            }
        );
    }

    #[test]
    fn a_budget_stops_at_its_limit_and_not_before() {
        let spent = UsageTotal {
            requests: 2,
            input_tokens: 900,
            output_tokens: 100,
            cost: 0.5,
            requests_without_cost: 0,
        };
        let budget = |max_tokens, max_cost| Budget {
            max_tokens,
            max_cost,
        };
        assert_eq!(budget(None, None).exhausted(&spent), None);
        assert_eq!(budget(Some(1001), Some(0.51)).exhausted(&spent), None);
        assert!(budget(Some(1000), None)
            .exhausted(&spent)
            .unwrap()
            .contains("1000 of 1000"));
        assert!(budget(None, Some(0.5))
            .exhausted(&spent)
            .unwrap()
            .contains("reported cost"));
        assert!(budget(None, None).is_unlimited() && !budget(Some(1), None).is_unlimited());
    }

    #[test]
    fn unset_limits_and_empty_totals_leave_the_json_as_it_was() {
        let settings: super::Settings =
            serde_json::from_value(json!({"provider": "local", "model": "mock"})).unwrap();
        let text = serde_json::to_value(&settings).unwrap();
        assert!(text.get("budget").is_none(), "{text}");
        let with: super::Settings = serde_json::from_value(
            json!({"provider": "local", "model": "mock", "budget": {"max_tokens": 5000}}),
        )
        .unwrap();
        assert_eq!(
            serde_json::to_value(&with).unwrap()["budget"],
            json!({"max_tokens": 5000})
        );
        let session = super::Session::new("id".into(), settings);
        assert!(serde_json::to_value(&session)
            .unwrap()
            .get("usage_total")
            .is_none());
    }

    #[test]
    fn empty_fallbacks_are_omitted_and_configured_routes_round_trip() {
        let bare: super::Settings =
            serde_json::from_value(json!({"provider": "local", "model": "mock"})).unwrap();
        let bare_json = serde_json::to_value(&bare).unwrap();
        assert!(bare_json.get("fallbacks").is_none(), "{bare_json}");

        let with_fb: super::Settings = serde_json::from_value(json!({
            "provider": "openai",
            "model": "gpt-4.1",
            "fallbacks": [{"provider": "anthropic", "model": "claude-sonnet-4-5"}]
        }))
        .unwrap();
        let fb_json = serde_json::to_value(&with_fb).unwrap();
        assert_eq!(
            fb_json["fallbacks"],
            json!([{"provider": "anthropic", "model": "claude-sonnet-4-5"}])
        );
    }

    #[test]
    fn v023_settings_and_session_defaults_omit_from_json() {
        let bare: super::Settings =
            serde_json::from_value(json!({"provider": "local", "model": "mock"})).unwrap();
        let sj = serde_json::to_value(&bare).unwrap();
        for key in [
            "mcp_on_demand",
            "allow_cross_session_messaging",
            "todo_reminder_interval",
            "subagent_provider",
            "subagent_model",
        ] {
            assert!(sj.get(key).is_none(), "expected {key} omitted in {sj}");
        }
        let sess = super::Session::new("s1".into(), bare);
        let sesj = serde_json::to_value(&sess).unwrap();
        for key in ["unread", "worktree_return", "active_ptc_subcall"] {
            assert!(sesj.get(key).is_none(), "expected {key} omitted in {sesj}");
        }
    }
}
