//! allpaka - decide whether splitting a model across your machines is worth it,
//! and if so, where to cut it.
// clap's derived `Subcommand` impl builds one large command tree; newer
// clippy flags its unoptimised stack frame. The derive output is not ours.
#![allow(unknown_lints, clippy::large_unopt_stack_frames)]

mod airbug;
mod autotune;
mod bench;
mod benchmark_report;
mod client;
mod config;
mod explain;
mod model_manager;
mod model_registry;
mod scheduler;
mod serving_runtime;
mod studio_window;
use allpaka_gguf as gguf;
mod airbug_llama;
mod pipeline;
mod pipeline_up;
mod rag_mcp;
mod report;
mod serve;
mod verify;
mod watch;
mod watch_split;

use allpaka_core::fleet::FleetMember;
use allpaka_core::{fleet, plan, presets, replicate, Model, PlanRequest, Speculation, Verdict};
use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "allpaka", version, about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Run a contiguous transformer stage on this machine.
    Stage {
        model: PathBuf,
        #[arg(long)]
        first: usize,
        #[arg(long)]
        end: usize,
        /// Same immutable model identity on every stage.
        #[arg(long)]
        model_id: String,
        #[arg(long, default_value = "127.0.0.1:9798")]
        bind: std::net::SocketAddr,
        #[arg(long, default_value_t = 4096)]
        context: usize,
    },
    /// Produce an executable stage manifest from the cluster planner.
    PipelinePlan {
        model: PathBuf,
        #[arg(long, default_value = "allpaka.toml")]
        config: PathBuf,
        #[arg(long)]
        model_id: String,
        /// Repeat node-name=host:port for every available worker.
        #[arg(long = "endpoint", required = true)]
        endpoints: Vec<String>,
        #[arg(long)]
        context: Option<u32>,
    },
    /// Start the stages (and gateway) a pipeline-plan manifest places on this machine.
    PipelineUp {
        /// The JSON `pipeline-plan` printed.
        manifest: PathBuf,
        /// Start the stages of this node; repeat for several.
        #[arg(long = "node")]
        nodes: Vec<String>,
        /// Start every stage here: a single-machine run.
        #[arg(long)]
        all: bool,
        /// Also start the chat gateway once every stage endpoint is listening.
        #[arg(long)]
        gateway: bool,
        /// This machine's path to the GGUF, when it differs from the manifest's.
        #[arg(long)]
        model: Option<PathBuf>,
        /// Host the stages bind to instead of the manifest's 0.0.0.0.
        #[arg(long)]
        bind_host: Option<String>,
        /// Address the gateway binds to.
        #[arg(long)]
        gateway_bind: Option<String>,
        /// Seconds to wait for the stage endpoints before starting the gateway.
        #[arg(long, default_value_t = 300)]
        wait_secs: u64,
    },
    /// Expose a distributed model to Studio through a local chat API.
    PipelineServe {
        #[arg(long, required = true, value_delimiter = ',')]
        stages: Vec<String>,
        /// GGUF supplies tokenizer metadata; no weights are loaded here.
        #[arg(long)]
        tokenizer: PathBuf,
        #[arg(long)]
        model_id: String,
        #[arg(long, default_value = "127.0.0.1:8099")]
        bind: std::net::SocketAddr,
        #[arg(long, default_value_t = 4096)]
        context: usize,
    },
    /// Execute prompt tokens through ordered remote model stages.
    Pipeline {
        #[arg(long, required = true, value_delimiter = ',')]
        stages: Vec<String>,
        #[arg(long, required = true, value_delimiter = ',')]
        tokens: Vec<u32>,
        #[arg(long, default_value_t = 4096)]
        context: usize,
        #[arg(long, default_value_t = 16)]
        generate: usize,
    },
    /// Open the native Forma Studio GGUF download manager.
    Models(allpaka_model_hub::Options),
    /// Open the multi-provider chat workspace without loading a local model.
    Studio {
        /// Launch the Allpaka Studio desktop window on this computer.
        #[arg(long, conflicts_with_all = ["worker_only", "join", "headless", "prompt", "dump_config", "acp", "profile"])]
        open: bool,
        /// Start with the local agents and coordinator invitations visible.
        #[arg(long, requires = "open", conflicts_with_all = ["team", "coordinator"])]
        client: bool,
        /// Show the team builder.
        #[arg(long, requires = "open")]
        coordinator: bool,
        /// Select a saved team in the builder.
        #[arg(long, requires = "open", value_name = "TEAM_ID")]
        team: Option<String>,
        /// Local model API port for the desktop client.
        #[arg(long, requires = "open", value_parser = clap::value_parser!(u16).range(1..))]
        model_port: Option<u16>,
        #[arg(
            long,
            default_value = "127.0.0.1:8100",
            default_value_if("lan", "true", "0.0.0.0:8100")
        )]
        bind: std::net::SocketAddr,
        /// Serve only authenticated Swarm tasks (requires ALLPAKA_CLUSTER_KEY).
        #[arg(long, conflicts_with_all = ["headless", "prompt", "dump_config", "acp"])]
        worker_only: bool,
        /// Discoverable LAN worker with automatic TLS. Uses UDP 45871 and the worker TCP port.
        #[arg(long, requires = "worker_only", conflicts_with_all = ["worker_cert", "worker_key"])]
        lan: bool,
        /// Connect only the local model API to a coordinator invitation. No inbound listener or files.
        #[arg(long, value_name = "INVITATION", conflicts_with_all = ["worker_only", "lan", "prompt", "headless", "dump_config", "acp", "worker_cert", "worker_key"])]
        join: Option<String>,
        /// TLS certificate chain in PEM for a manually configured HTTPS worker.
        #[arg(long, requires_all = ["worker_only", "worker_key"])]
        worker_cert: Option<PathBuf>,
        /// TLS private key file in PEM. Keep it on the worker.
        #[arg(long, requires_all = ["worker_only", "worker_cert"])]
        worker_key: Option<PathBuf>,
        #[arg(long, default_value = ".")]
        workspace: PathBuf,
        /// Conversation storage directory (defaults to OS user data directory).
        #[arg(long)]
        data_dir: Option<PathBuf>,
        /// Optional named execution profile (default, coding-safe, autonomous-goal, research).
        #[arg(long)]
        profile: Option<String>,
        /// Run headless without opening a browser window.
        #[arg(long)]
        headless: bool,
        /// Execute a single non-interactive prompt and print JSON output to stdout.
        #[arg(long)]
        prompt: Option<String>,
        /// Print resolved Studio configuration and profiles as JSON and exit.
        #[arg(long)]
        dump_config: bool,
        /// Run the Agent Client Protocol (ACP) JSON-RPC 2.0 server over stdio.
        #[arg(long)]
        acp: bool,
    },
    /// Explain the resolved GPU execution path for one GGUF model.
    Explain {
        #[arg(value_name = "GGUF")]
        engine: PathBuf,
        #[arg(long, default_value = "auto")]
        profile: String,
        #[arg(long)]
        json: bool,
    },
    /// Benchmark runtime profiles and cache the fastest compatible plan.
    Autotune {
        #[arg(value_name = "GGUF")]
        engine: PathBuf,
        #[arg(long)]
        cache: Option<PathBuf>,
        #[arg(long)]
        force: bool,
        /// What to tune for: latency (decode rate), throughput (long prompt
        /// plus short answer) or memory (least working memory within 10% of
        /// the fastest decode). `serve` picks the entry by ALLPAKA_WORKLOAD.
        #[arg(long, default_value = "latency")]
        workload: autotune::Workload,
    },
    /// Print an example allpaka.toml to stdout.
    Init,

    /// List the built-in hardware presets.
    Presets,

    /// Read a GGUF file's architecture metadata.
    Inspect {
        /// Path to a .gguf model file.
        model: PathBuf,
        /// Census a vision projector (`mmproj`) instead of a text model: the
        /// `clip.*` metadata and the tensors grouped by top-level name prefix.
        #[arg(long)]
        mmproj: bool,
    },

    /// Convert an MLX checkpoint directory into a GGUF this engine runs.
    ///
    /// Weights of four bits or fewer become Q4_K, wider ones Q8_0. The
    /// checkpoint is only read; the output file must not exist.
    ImportMlx {
        /// Directory with config.json, tokenizer.json and *.safetensors.
        checkpoint: PathBuf,
        /// Path of the .gguf file to write.
        output: PathBuf,
    },

    /// Measure the network path between two machines.
    ///
    /// Start `allpaka bench --serve` on one machine, then run
    /// `allpaka bench --connect <host>:9797` on the other.
    Bench {
        /// Listen for a benchmarking client.
        #[arg(long, conflicts_with = "connect")]
        serve: bool,
        /// Address to bind when serving.
        #[arg(long, default_value = "127.0.0.1:9797")]
        bind: String,
        /// Address of a bench server to measure against.
        #[arg(long)]
        connect: Option<String>,
        /// Measure this machine's own CPU-RAM read bandwidth instead of a
        /// network path. Run it on each machine; it prints the
        /// mem_bandwidth_gbps line to record.
        #[arg(long, conflicts_with_all = ["serve", "connect"])]
        mem: bool,
        /// Benchmark the inference engine on a model: prefill and decode
        /// rates. Run before and after every optimisation.
        #[arg(long, conflicts_with_all = ["serve", "connect", "mem"])]
        engine: Option<PathBuf>,
        /// Typed runtime profile and overrides from allpaka.toml.
        #[arg(long, requires = "engine")]
        config: Option<PathBuf>,
        /// Draft model for speculative decoding (with --engine): decodes
        /// twice, plain and speculative, and asserts the streams match.
        #[arg(long, requires = "engine")]
        draft: Option<PathBuf>,
    },

    /// Paired allpaka vs llama.cpp throughput via airbug (AB/BA process pairs).
    Airbug(AirbugArgs),

    /// Place several models one per memory pool, one endpoint each.
    ///
    /// The other arrangement: instead of splitting one model across machines,
    /// give each pool its own model and each agent its own endpoint. The
    /// machines then never talk to each other.
    Fleet {
        /// Cluster and agent description. Agents normally live in the
        /// `[[agents]]` section here rather than on the command line.
        #[arg(long, default_value = "allpaka.toml")]
        config: PathBuf,
        /// Ad-hoc model, repeated per agent. Overrides `[[agents]]` entirely,
        /// for trying something without editing the config.
        #[arg(long = "model")]
        models: Vec<PathBuf>,
        /// Context for the ad-hoc models above. Ignored when agents come from
        /// the config, which carries a context per agent.
        #[arg(long)]
        ctx: Option<u32>,
    },

    /// Print the llama-server command for every placed agent.
    ///
    /// Takes the same `[[agents]]` the planner uses, so what launches is what
    /// was planned - the two cannot drift apart.
    Launch {
        /// Cluster and agent description.
        #[arg(long, default_value = "allpaka.toml")]
        config: PathBuf,
    },

    /// Serve a model over an OpenAI-compatible chat API, on our own engine.
    Serve(ServeArgs),

    /// Probe a running `allpaka serve`: /health plus /stats.
    Status {
        /// Address of the running server.
        #[arg(long, default_value = client::DEFAULT_ADDR)]
        addr: String,
    },

    /// Watch a running `allpaka serve` as a phase plus conditions.
    ///
    /// Polls /health, /v1/models, /stats and /resources and prints only the
    /// transitions between them, so the output is the lifecycle rather than a
    /// wall of JSON.
    Watch {
        /// Address of the running server.
        #[arg(long, default_value = client::DEFAULT_ADDR)]
        addr: String,
        /// Poll interval, milliseconds. Also caps how long a single probe waits.
        #[arg(long, default_value_t = 500)]
        interval_ms: u64,
        /// One JSON object per transition, for scripts.
        #[arg(long)]
        json: bool,
        /// Watch a layer split instead: the manifest `pipeline-plan` printed.
        /// Probes every stage endpoint; `--addr` is then ignored.
        #[arg(long)]
        manifest: Option<PathBuf>,
        /// With --manifest: the cluster config, to check that every hop between
        /// two machines was measured.
        #[arg(long)]
        config: Option<PathBuf>,
        /// With --manifest: the chat gateway's address, to probe it too.
        #[arg(long)]
        gateway: Option<String>,
        /// With --manifest: print the current status and exit.
        #[arg(long)]
        once: bool,
    },

    /// Send one chat request to a running `allpaka serve`.
    Chat {
        /// The user prompt.
        prompt: String,
        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,
        /// Hand the server the rag_search/rag_read schemas so its built-in
        /// RAG tool-loop can run.
        #[arg(long)]
        rag: bool,
        /// Generation cap.
        #[arg(long, default_value_t = 800)]
        max_tokens: u32,
        /// Model name sent in the request body.
        #[arg(long, default_value = "qwen3")]
        model_name: String,
        /// Address of the running server.
        #[arg(long, default_value = client::DEFAULT_ADDR)]
        addr: String,
    },

    /// RAG smoke test against a running `allpaka serve`: forces rag_search and
    /// fails unless the tool-loop actually ran.
    RagTest {
        /// Model name sent in the request body.
        #[arg(long, default_value = "qwen3")]
        model_name: String,
        /// Address of the running server.
        #[arg(long, default_value = client::DEFAULT_ADDR)]
        addr: String,
    },

    /// Compare our engine's logits against a running llama-server.
    ///
    /// Start the reference first with the SAME model:
    ///   llama-server -m <model.gguf> --port 8080
    Verify {
        /// Path to the .gguf both engines load.
        #[arg(long)]
        model: PathBuf,
        /// Address of the llama-server reference.
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Prompt to compare on.
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        /// How many of the reference's top tokens to compare.
        #[arg(long, default_value_t = 10)]
        top: usize,
        /// Greedy decode steps to verify after the prefill comparison. The
        /// decode path is a different code path from prefill; 0 skips it.
        #[arg(long, default_value_t = 6)]
        decode: usize,
        /// Maximum acceptable |log-prob| difference. Defaults to 0.15 for a
        /// dense model of up to 32 layers, 0.4 for a deeper one (0.9 per decode step) and 0.5 for a
        /// MoE: llama.cpp's own backends disagree by up to 0.24 on Qwen3-32B
        /// and 0.45 on Qwen3-30B-A3B, so a tighter default would fail a
        /// correct engine.
        #[arg(long)]
        tol: Option<f64>,
        /// Record the reference alone into this file (prompt tokens and its
        /// top log-probs along its own greedy continuation), without loading
        /// the model here. With `--replay` later, a model too large to sit
        /// next to llama-server is still compared on the GPU.
        #[arg(long, conflicts_with = "replay")]
        record: Option<PathBuf>,
        /// Compare against a reference recorded with `--record`, without a
        /// running llama-server.
        #[arg(long)]
        replay: Option<PathBuf>,
    },

    /// Split one model across the cluster by layers.
    Plan {
        /// Path to a .gguf model file.
        #[arg(long)]
        model: PathBuf,
        /// Cluster description.
        #[arg(long, default_value = "allpaka.toml")]
        config: PathBuf,
        /// Context length to budget KV cache for.
        #[arg(long)]
        ctx: Option<u32>,
        /// Prompt length used to estimate one-off activation transfer.
        #[arg(long)]
        prompt: Option<u32>,
        /// Draft model for speculative decoding. It runs on the head node and
        /// never crosses the network; the full model then verifies several
        /// drafted tokens in one pass, so one round trip buys several tokens.
        #[arg(long)]
        draft: Option<PathBuf>,
        /// How many tokens the draft proposes per cycle.
        #[arg(long, default_value_t = 4)]
        draft_len: u32,
        /// Fraction of drafted tokens accepted. Measure it; do not guess.
        #[arg(long, default_value_t = 0.7)]
        accept: f64,
    },
}

// Arguments of `allpaka airbug`. No doc comment: clap would take it as the
// subcommand's about text instead of the variant's.
#[derive(clap::Args)]
struct AirbugArgs {
    /// GGUF model path.
    #[arg(value_name = "GGUF")]
    model: PathBuf,
    /// Prefill tokens (ALLPAKA_BENCH_PP / llama -p).
    #[arg(long, default_value_t = 480)]
    pp: u32,
    /// Decode tokens (ALLPAKA_BENCH_TG / llama -n).
    #[arg(long, default_value_t = 32)]
    tg: u32,
    /// Independent AB/BA process pairs.
    #[arg(long, default_value_t = 5)]
    repeats: u32,
    /// Discarded warmup pairs before measurement (GPU clock settle).
    #[arg(long, default_value_t = 1)]
    warmup: u32,
    /// Sleep between engines within a pair, milliseconds.
    #[arg(long, default_value_t = 1500)]
    cooldown_ms: u64,
    /// Statistical margin for airbug decisions, independent of the throughput targets.
    #[arg(long, default_value_t = 5.0)]
    threshold: f64,
    /// allpaka binary (default: this executable / ALLPAKA_BIN).
    #[arg(long)]
    allpaka: Option<PathBuf>,
    /// llama-bench binary (default: llama-bench / LLAMA_BENCH).
    #[arg(long)]
    llama_bench: Option<PathBuf>,
    /// Require at least 1.01x llama median tok/s for prefill and 1.15x for decode.
    #[arg(long)]
    check: bool,
    /// Output directory for run.json / comparison.json / raw logs.
    #[arg(long)]
    out: Option<PathBuf>,
}

// Arguments of `allpaka serve`; see `AirbugArgs` for the missing doc comment.
#[derive(clap::Args)]
struct ServeArgs {
    /// Path to a .gguf to serve; repeat --model for multi-model serving.
    #[arg(long, required = true)]
    model: Vec<PathBuf>,
    /// Address to listen on.
    #[arg(long, default_value = "127.0.0.1:8099")]
    bind: String,
    /// Typed runtime profile and overrides from allpaka.toml.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Maximum accepted connections waiting for inference.
    #[arg(long, default_value_t = 256)]
    max_queued: usize,
    /// Maximum requests selected in one model-aware scheduling batch.
    #[arg(long, default_value_t = 16)]
    max_batch: usize,
    /// Maximum aggregate prompt tokens in a scheduling batch.
    #[arg(long, default_value_t = 32768)]
    batch_context_tokens: usize,
    /// Total resident model budget in GiB; zero means unlimited.
    #[arg(long, default_value_t = 0)]
    model_budget_gib: u64,
    /// Shared weights, prefix capacity and KV/SSM admission budget; zero is unlimited.
    /// GPU scratch and process overhead are not included yet.
    #[arg(long, default_value_t = 0)]
    memory_budget_mib: u64,
    /// Prefix-cache budget in MiB.
    #[arg(long, default_value_t = 512)]
    prefix_cache_mib: usize,
}

fn main() -> Result<()> {
    if let Ok(profile) = std::env::var("ALLPAKA_PROFILE") {
        let profile: allpaka_backend::profile::RuntimeProfile = profile.parse()?;
        let resolved = profile.resolve_with_env();
        let _ = allpaka_backend::runtime::install(resolved.policy);
    }
    let cli = Cli::parse();
    airbug::install();
    pipeline_up::exit_with_parent();
    dispatch(cli.command)
}

/// One function per subcommand; the arms only unpack clap's fields.
fn dispatch(command: Command) -> Result<()> {
    match command {
        Command::Models(options) => model_manager::run(options),
        Command::Studio {
            open: true,
            bind,
            workspace,
            data_dir,
            client,
            coordinator,
            team,
            model_port,
            ..
        } => studio_window::run(studio_window::Window {
            bind,
            workspace,
            data_dir,
            client,
            coordinator,
            team,
            model_port,
        }),
        Command::Studio {
            open: false,
            client: _,
            coordinator: _,
            team: _,
            model_port: _,
            bind,
            worker_only,
            lan,
            join,
            worker_cert,
            worker_key,
            workspace,
            data_dir,
            profile,
            headless,
            prompt,
            dump_config,
            acp,
        } => allpaka_chat::run_with_options(allpaka_chat::StudioOptions {
            bind,
            worker_only,
            lan,
            join,
            worker_cert,
            worker_key,
            workspace,
            data_dir,
            profile,
            headless,
            prompt,
            dump_config,
            acp,
        }),
        Command::Explain {
            engine,
            profile,
            json,
        } => explain::run(&engine, &profile, json),
        Command::Autotune {
            engine,
            cache,
            force,
            workload,
        } => autotune::run(&engine, cache.as_deref(), force, workload),
        Command::Init => run_init(),
        Command::PipelinePlan {
            model,
            config,
            model_id,
            endpoints,
            context,
        } => pipeline::plan_manifest(&model, &config, &model_id, &endpoints, context),
        Command::PipelineUp {
            manifest,
            nodes,
            all,
            gateway,
            model,
            bind_host,
            gateway_bind,
            wait_secs,
        } => pipeline_up::run(
            &manifest,
            &pipeline_up::Options {
                nodes: &nodes,
                all,
                gateway,
                model: model.as_deref(),
                bind_host: bind_host.as_deref(),
                gateway_bind: gateway_bind.as_deref(),
            },
            wait_secs,
        ),
        Command::PipelineServe {
            stages,
            tokenizer,
            model_id,
            bind,
            context,
        } => pipeline::serve_chat(&stages, &tokenizer, &model_id, bind, context),
        Command::Stage {
            model,
            first,
            end,
            model_id,
            bind,
            context,
        } => pipeline::serve(&model, first, end, model_id, bind, context),
        Command::Pipeline {
            stages,
            tokens,
            context,
            generate,
        } => pipeline::generate(&stages, &tokens, context, generate),
        Command::Presets => run_presets(),
        Command::Inspect { model, mmproj } => run_inspect(&model, mmproj),
        Command::ImportMlx { checkpoint, output } => {
            let done = allpaka_mlx::import(&checkpoint, &output)?;
            println!(
                "{}: {} tensors, {:.2} GiB, architecture {}",
                output.display(),
                done.tensors,
                done.bytes as f64 / (1u64 << 30) as f64,
                done.architecture
            );
            Ok(())
        }
        Command::Bench {
            serve,
            bind,
            connect,
            mem,
            engine,
            draft,
            config,
        } => run_bench(serve, bind, connect, mem, engine, draft, config),
        Command::Airbug(args) => run_airbug(args),
        Command::Plan {
            model,
            config: config_path,
            ctx,
            prompt,
            draft,
            draft_len,
            accept,
        } => run_plan_command(&model, &config_path, ctx, prompt, draft, draft_len, accept),
        Command::Fleet {
            config: config_path,
            models,
            ctx,
        } => run_fleet(&config_path, &models, ctx),
        Command::Launch {
            config: config_path,
        } => run_launch(&config_path),
        Command::Verify {
            model,
            addr,
            prompt,
            top,
            tol,
            decode,
            record,
            replay,
        } => match (record, replay) {
            (Some(file), _) => verify::record(&addr, &prompt, top, decode, &file),
            (None, Some(file)) => verify::replay(&model, &file, tol),
            (None, None) => verify::run(&model, &addr, &prompt, top, tol, decode),
        },
        Command::Serve(args) => run_serve(args),
        Command::Status { addr } => client::status(&addr),
        Command::Watch {
            addr,
            interval_ms,
            json,
            manifest,
            config,
            gateway,
            once,
        } => {
            let interval = std::time::Duration::from_millis(interval_ms);
            match manifest {
                Some(manifest) => watch_split::watch(
                    &manifest,
                    config.as_deref(),
                    gateway.as_deref(),
                    interval,
                    json,
                    once,
                ),
                None => watch::watch(&addr, interval, json),
            }
        }
        Command::Chat {
            prompt,
            system,
            rag,
            max_tokens,
            model_name,
            addr,
        } => client::chat(
            &addr,
            &prompt,
            system.as_deref(),
            rag,
            max_tokens,
            &model_name,
        ),
        Command::RagTest { model_name, addr } => client::rag_test(&addr, &model_name),
    }
}

fn run_init() -> Result<()> {
    print!("{}", config::EXAMPLE);
    Ok(())
}

fn run_presets() -> Result<()> {
    report::presets(presets::PRESETS);
    Ok(())
}

fn run_inspect(model: &std::path::Path, mmproj: bool) -> Result<()> {
    if mmproj {
        report::vision_census(model, &gguf::vision::VisionCensus::read(model)?);
    } else {
        report::gguf(model, &gguf::read(model)?);
    }
    Ok(())
}

fn run_bench(
    serve: bool,
    bind: String,
    connect: Option<String>,
    mem: bool,
    engine: Option<PathBuf>,
    draft: Option<PathBuf>,
    config: Option<PathBuf>,
) -> Result<()> {
    match (engine, mem, serve, connect) {
        (Some(model), _, _, _) => {
            apply_runtime_config(config.as_deref(), Some(&model))?;
            bench::measure_engine(&model, draft.as_deref())
        }
        (None, true, _, _) => bench::measure_memory(),
        (None, false, true, _) => bench::serve(&bind),
        (None, false, false, Some(addr)) => {
            println!("measuring path to {addr} ...");
            let link = bench::measure(&addr)?;
            report::link(&link);
            Ok(())
        }
        (None, false, false, None) => {
            bail!("pass --serve, --connect <host:port>, --mem, or --engine <model>")
        }
    }
}

fn run_airbug(args: AirbugArgs) -> Result<()> {
    let AirbugArgs {
        model,
        pp,
        tg,
        repeats,
        warmup,
        cooldown_ms,
        threshold,
        allpaka,
        llama_bench,
        check,
        out,
    } = args;
    airbug_llama::run(airbug_llama::Options {
        model,
        pp,
        tg,
        repeats,
        warmup,
        cooldown_ms,
        threshold_percent: threshold,
        check,
        allpaka_bin: airbug_llama::resolve_allpaka_bin(allpaka)?,
        llama_bench: airbug_llama::resolve_llama_bench(llama_bench),
        out: out.unwrap_or_else(airbug_llama::default_out_dir),
    })
}

/// `allpaka plan`: reads the draft model, when there is one, before planning.
fn run_plan_command(
    model: &std::path::Path,
    config_path: &std::path::Path,
    ctx: Option<u32>,
    prompt: Option<u32>,
    draft: Option<PathBuf>,
    draft_len: u32,
    accept: f64,
) -> Result<()> {
    let spec = match draft {
        None => None,
        Some(path) => {
            if !(0.0..=1.0).contains(&accept) {
                bail!("--accept must be between 0 and 1, got {accept}");
            }
            let d = gguf::read(&path)?;
            Some(Speculation {
                draft_weight_bytes: d.file_bytes,
                draft_tokens: draft_len,
                acceptance_rate: accept,
            })
        }
    };
    run_plan(model, config_path, ctx, prompt, spec)
}

fn run_serve(args: ServeArgs) -> Result<()> {
    let ServeArgs {
        model,
        bind,
        config,
        max_queued,
        max_batch,
        batch_context_tokens,
        model_budget_gib,
        memory_budget_mib,
        prefix_cache_mib,
    } = args;
    apply_runtime_config(config.as_deref(), model.first().map(PathBuf::as_path))?;
    let limits = serving_runtime::ServingLimits {
        max_queued,
        max_batch,
        max_batch_context_tokens: batch_context_tokens,
        model_budget_bytes: if model_budget_gib == 0 {
            u64::MAX
        } else {
            model_budget_gib.saturating_mul(1 << 30)
        },
        prefix_budget_bytes: prefix_cache_mib.saturating_mul(1 << 20),
        memory_budget_bytes: if memory_budget_mib == 0 {
            u64::MAX
        } else {
            memory_budget_mib
                .checked_mul(1 << 20)
                .context("memory budget overflow")?
        },
    };
    serve::run(&model, &bind, limits)
}

/// Runtime knobs for a run on the local engine. With `--config`, its typed
/// runtime section; without, the autotune cache entry for `model` (if any)
/// and then the default runtime config. A bad `--config` fails here, before
/// any limits are checked.
fn apply_runtime_config(
    config: Option<&std::path::Path>,
    model: Option<&std::path::Path>,
) -> Result<()> {
    if config.is_none() {
        if let Some(model) = model {
            autotune::apply_cached(model, None)?;
        }
    }
    let runtime = config.map(config::Config::load).transpose()?;
    runtime
        .as_ref()
        .map_or_else(config::RuntimeConfig::default, |c| c.runtime.clone())
        .apply();
    Ok(())
}

/// Build the planner's view of a model from a GGUF file on disk.
fn load_model(path: &std::path::Path, kv_cache_dtype_bytes: u64) -> Result<Model> {
    let info = gguf::read(path)?;
    Ok(Model {
        name: path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| info.architecture.clone()),
        n_layers: info.block_count,
        hidden_size: info.embedding_length,
        total_weight_bytes: info.file_bytes,
        kv_bytes_per_token_per_layer: info.kv_bytes_per_token_per_layer(kv_cache_dtype_bytes),
        activation_bytes: 2,
        active_weight_fraction: info.active_weight_fraction(),
        param_count: info.param_count,
    })
}

fn run_fleet(config_path: &std::path::Path, ad_hoc: &[PathBuf], ctx: Option<u32>) -> Result<()> {
    let cfg = config::Config::load(config_path).with_context(|| {
        format!(
            "loading cluster config; run `allpaka init > {}` to create one",
            config_path.display()
        )
    })?;
    let nodes = cfg.resolve_nodes()?;
    let kv = cfg.defaults.kv_cache_dtype_bytes;

    let members: Vec<FleetMember> = if !ad_hoc.is_empty() {
        ad_hoc
            .iter()
            .map(|p| {
                Ok(FleetMember {
                    model: load_model(p, kv)?,
                    context_tokens: ctx.unwrap_or(cfg.defaults.context_tokens),
                    prompt_tokens: cfg.defaults.prompt_tokens,
                    pin: None,
                    speculation: None,
                })
            })
            .collect::<Result<_>>()?
    } else {
        members_from_config(&cfg, config_path)?
    };

    let plan = fleet(&members, &nodes)?;
    let ports: Vec<Option<u16>> = if ad_hoc.is_empty() {
        cfg.agents.iter().map(|a| a.port).collect()
    } else {
        vec![None; members.len()]
    };
    report::fleet(&members, &nodes, &plan, &ports);
    Ok(())
}

/// Build the fleet members declared in `[[agents]]`.
fn members_from_config(
    cfg: &config::Config,
    config_path: &std::path::Path,
) -> Result<Vec<FleetMember>> {
    if cfg.agents.is_empty() {
        bail!(
            "{} declares no [[agents]]; add them there, or pass --model for a one-off",
            config_path.display()
        );
    }
    let kv = cfg.defaults.kv_cache_dtype_bytes;
    cfg.agents
        .iter()
        .map(|a| {
            let mut model = load_model(&a.model, kv)?;
            // The agent's own name is what the operator recognises; the
            // file stem is an implementation detail of where it was saved.
            model.name = a.name.clone();
            let speculation = match &a.draft {
                None => None,
                Some(d) => {
                    if !(0.0..=1.0).contains(&a.accept) {
                        bail!("agent {:?}: accept must be between 0 and 1", a.name);
                    }
                    Some(Speculation {
                        draft_weight_bytes: gguf::read(d)?.file_bytes,
                        draft_tokens: a.draft_len,
                        acceptance_rate: a.accept,
                    })
                }
            };
            Ok(FleetMember {
                model,
                context_tokens: a.ctx.unwrap_or(cfg.defaults.context_tokens),
                prompt_tokens: a.prompt.unwrap_or(cfg.defaults.prompt_tokens),
                pin: cfg.pin_index(a)?,
                speculation,
            })
        })
        .collect()
}

fn run_launch(config_path: &std::path::Path) -> Result<()> {
    let cfg = config::Config::load(config_path).with_context(|| {
        format!(
            "loading cluster config; run `allpaka init > {}` to create one",
            config_path.display()
        )
    })?;
    let nodes = cfg.resolve_nodes()?;
    let members = members_from_config(&cfg, config_path)?;
    let plan = fleet(&members, &nodes)?;
    report::launch(&cfg, &nodes, &plan);
    Ok(())
}

fn run_plan(
    model_path: &std::path::Path,
    config_path: &std::path::Path,
    ctx: Option<u32>,
    prompt: Option<u32>,
    speculation: Option<Speculation>,
) -> Result<()> {
    let cfg = config::Config::load(config_path).with_context(|| {
        format!(
            "loading cluster config; run `allpaka init > {}` to create one",
            config_path.display()
        )
    })?;
    let nodes = cfg.resolve_nodes()?;

    let req = PlanRequest {
        context_tokens: ctx.unwrap_or(cfg.defaults.context_tokens),
        prompt_tokens: prompt.unwrap_or(cfg.defaults.prompt_tokens),
        speculation,
    };

    let model = load_model(model_path, cfg.defaults.kv_cache_dtype_bytes)?;

    let fabric = cfg.resolve_fabric()?;
    if fabric.is_empty() {
        report::missing_link(&nodes, &model, &req);
        return Ok(());
    }

    let verdict = plan(&nodes, &model, &fabric, &req);
    report::verdict(&nodes, &model, &req, &fabric, &verdict);

    // Replication is a different question, so it is reported next to the split
    // rather than folded into the verdict.
    let reference = match &verdict {
        Verdict::SplitWins { plan, .. }
        | Verdict::SplitRequired { plan }
        | Verdict::UseSingleNode { plan, .. } => Some(plan),
        Verdict::Infeasible { .. } => None,
    };
    if let Some(reference) = reference {
        report::replication(replicate(&nodes, &model, &req).as_ref(), reference);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_cli_accepts_an_explicit_directory_and_headless_check() {
        let cli =
            Cli::try_parse_from(["allpaka", "models", "--directory", "model files", "--check"])
                .unwrap();
        assert!(
            matches!(cli.command, Command::Models(o) if o.check && o.directory.as_deref()==Some(std::path::Path::new("model files")))
        );
        let cli = Cli::try_parse_from(["allpaka", "models"]).unwrap();
        assert!(matches!(cli.command, Command::Models(o) if !o.check && o.directory.is_none()));
        for flag in ["--mcp", "--code-mode"] {
            Cli::try_parse_from(["allpaka", "models", flag]).unwrap();
            assert!(Cli::try_parse_from(["allpaka", "models", flag, "--check"]).is_err());
        }
        assert!(Cli::try_parse_from(["allpaka", "models", "--server", "192.0.2.10:80"]).is_err());
        Cli::try_parse_from([
            "allpaka",
            "models",
            "--call",
            "models_list",
            "--json",
            "{}",
            "--repository",
            "my=https://example.org/index.json",
        ])
        .unwrap();
    }

    #[test]
    fn studio_desktop_and_headless_are_separate_modes() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(
                ["allpaka", "studio"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
        };
        assert!(parse(&["--open", "--client", "--model-port", "18099"]).is_ok());
        assert!(parse(&["--open", "--team", "saved"]).is_ok());
        assert!(parse(&["--open", "--coordinator"]).is_ok());
        for invalid in [
            &["--client"][..],
            &["--open", "--client", "--coordinator"],
            &["--open", "--worker-only"],
            &["--open", "--headless"],
            &["--open", "--join", "x"],
            &["--open", "--model-port", "0"],
        ] {
            assert!(parse(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn studio_cli_parses_headless_acp_profile_and_prompt_flags() {
        let cli = Cli::try_parse_from([
            "allpaka",
            "studio",
            "--profile",
            "coding-safe",
            "--headless",
            "--prompt",
            "ping",
            "--dump-config",
            "--acp",
        ])
        .expect("CLI parse must succeed");
        match cli.command {
            Command::Studio {
                profile,
                headless,
                prompt,
                dump_config,
                acp,
                ..
            } => {
                assert_eq!(profile.as_deref(), Some("coding-safe"));
                assert!(headless);
                assert_eq!(prompt.as_deref(), Some("ping"));
                assert!(dump_config);
                assert!(acp);
            }
            _ => panic!("expected Studio command"),
        }
    }
}
