//! CPU budget of one serving request, stage by stage.
//!
//! None of this is visible to the GPU benches: every stage here is serial with
//! the forward pass and runs once per request, or once per streamed token, so it
//! is time a harness waits between the model's steps. The numbers decide which
//! stage is worth optimizing at all: a stage under a few percent of a request is
//! left alone however wasteful it looks.
//!
//! The shapes come from what an agent harness sends: a system prompt, a few
//! dozen tool declarations, and a conversation that grows one turn per call.
//!
//! ```sh
//! cargo test -p allpaka-cli --bins --locked --release request_bench -- --ignored --nocapture
//! ```

use crate::serve::messages::{
    append_valid_utf8, parse_tool_calls_checked, render_messages, stream_safe_len,
};
use serde_json::{json, Value};
use std::time::Instant;

/// Rounds per stage, best round reported: a foreign build in the background
/// skews every other statistic.
const ROUNDS: usize = 9;

fn prose_words(n: usize) -> String {
    let pool = [
        "the",
        "model",
        "returns",
        "a",
        "long",
        "answer",
        "with",
        "code",
        "and",
        "cjk",
        "日本語",
        "emoji",
        "\u{1f9e0}",
        "commas,",
        "and",
        "newlines",
    ];
    let mut out = String::new();
    for i in 0..n {
        out.push_str(pool[(i * 7 + 3) % pool.len()]);
        out.push(if i % 12 == 11 { '\n' } else { ' ' });
    }
    out
}

/// `n` tool declarations shaped like an agent harness's: a description and a
/// closed property list, a few hundred bytes of JSON each.
fn tools(n: usize) -> Vec<Value> {
    (0..n)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("workspace_search_{i}"),
                "description": "Search the bound workspace for a phrase and return the \
                    matching files with the surrounding lines, ranked by recency of edit.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "phrase to look for"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                        "mode": {"enum": ["exact", "fuzzy", "regex"]},
                        "globs": {"type": "array", "items": {"type": "string"}},
                        "since_days": {"type": "number"},
                        "deep": {"type": "boolean"},
                        "scope": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "branch": {"type": "string"}
                            },
                            "additionalProperties": false
                        }
                    },
                    "required": ["query", "limit"],
                    "additionalProperties": false
                }
            }})
        })
        .collect()
}

/// A conversation of `turns` exchanges with the tool results an agent loop
/// accumulates between them, which is where a real prompt grows fastest.
fn conversation(turns: usize, tool_count: usize) -> Vec<Value> {
    let mut out = vec![json!({"role": "system", "content": prose_words(600)})];
    for turn in 0..turns {
        out.push(json!({"role": "user", "content": prose_words(80)}));
        if turn + 1 < turns {
            out.push(json!({"role": "assistant", "content": "", "tool_calls": [{
                "id": format!("call_{turn}"),
                "type": "function",
                "function": {
                    "name": format!("workspace_search_{}", turn % tool_count),
                    "arguments": json!({"query": prose_words(6), "limit": 12}).to_string()
                }
            }]}));
            out.push(
                json!({"role": "tool", "tool_call_id": format!("call_{turn}"),
                "content": prose_words(400)}),
            );
        }
    }
    out
}

/// One chat request body, the bytes `ingress` hands to serde.
fn body(turns: usize, tool_count: usize) -> String {
    json!({
        "model": "qwen3-30b",
        "messages": conversation(turns, tool_count),
        "tools": tools(tool_count),
        "max_tokens": 2048,
        "temperature": 0.2,
        "stream": true
    })
    .to_string()
}

fn best_of<T>(mut work: impl FnMut() -> T) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..ROUNDS {
        let t = Instant::now();
        std::hint::black_box(work());
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

/// One streamed reply, token by token: the pair "emit_stream" runs per token,
/// and the two timings compare resuming the tag scan from what was already sent
/// against re-reading the whole reply, which is what it used to do.
fn stream_cost(pieces: &[Vec<u8>]) -> (f64, f64) {
    let mut raw: Vec<u8> = Vec::new();
    let mut decoded = 0usize;
    let mut buf = String::new();
    let mut resumed = 0f64;
    let mut whole = 0f64;
    let mut emitted = 0usize;
    for piece in pieces {
        raw.extend_from_slice(piece);
        append_valid_utf8(&raw, &mut decoded, &mut buf, 0);
        let t = Instant::now();
        let safe = stream_safe_len(&buf, emitted);
        resumed += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let want = stream_safe_len(&buf, 0);
        whole += t.elapsed().as_secs_f64();
        // The resumed scan is only an optimization if it answers the same.
        assert_eq!(
            safe,
            want,
            "resumed scan drifted at byte {} of {} bytes",
            emitted,
            buf.len()
        );
        emitted = emitted.max(safe);
        std::hint::black_box(&buf[..safe]);
    }
    (resumed, whole)
}
#[test]
#[ignore = "CPU budget of one serving request"]
fn request_stages() {
    // Tokens of about what a byte-level model decodes per step, at three reply
    // lengths: a quadratic stage shows up as a cost growing faster than x4 per
    // quadrupling, which is the only way to tell it from a constant overhead.
    let mut pieces = Vec::new();
    let mut written = 0usize;
    while written < 131_072 {
        let word = prose_words(3);
        written += word.len();
        pieces.push(word.into_bytes());
    }

    for (target, label) in [
        (8_192usize, "8 KiB"),
        (32_768, "32 KiB"),
        (131_072, "128 KiB"),
    ] {
        let mut written = 0usize;
        let part: Vec<Vec<u8>> = pieces
            .iter()
            .take_while(|piece| {
                written += piece.len();
                written <= target
            })
            .cloned()
            .collect();
        let (mut t_stream, mut t_whole) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            let (r, w) = stream_cost(&part);
            t_stream = t_stream.min(r);
            t_whole = t_whole.min(w);
        }
        println!(
            "   stream assembly {label}: resumed {:.2} ms vs whole-buffer {:.2} ms over {} tokens ({:.2} vs {:.2} us/token)",
            t_stream * 1e3,
            t_whole * 1e3,
            part.len(),
            t_stream * 1e6 / part.len() as f64,
            t_whole * 1e6 / part.len() as f64
        );
    }

    for (turns, tool_count) in [(4, 12), (24, 40), (64, 40)] {
        let raw = body(turns, tool_count);
        let parsed: Value = serde_json::from_str(&raw).unwrap();
        let messages = parsed["messages"].as_array().unwrap().clone();
        let declared = parsed["tools"].as_array().unwrap().clone();
        let rendered = render_messages(&messages, Some(&declared), None);
        let prompt: usize = rendered.iter().map(|(_, content)| content.len()).sum();

        let t_parse = best_of(|| {
            std::hint::black_box(serde_json::from_str::<Value>(&raw).unwrap());
        });
        let t_render = best_of(|| {
            std::hint::black_box(render_messages(&messages, Some(&declared), None));
        });
        // The same render with no declarations: the difference is one request's
        // worth of schema serialization.
        let t_plain = best_of(|| std::hint::black_box(render_messages(&messages, None, None)));
        let t_env = best_of(|| {
            std::hint::black_box(std::env::var("ALLPAKA_TOOL_GRAMMAR").is_ok());
        });
        let (t_stream, t_whole) = stream_cost(&pieces);

        println!(
            "== {turns} turns, {tool_count} tools: body {} KiB, prompt {} KiB",
            raw.len() / 1024,
            prompt / 1024
        );
        println!(
            "   parse {:.2} ms | render {:.2} ms (schemas {:.2} ms) | env probe {:.4} ms",
            t_parse * 1e3,
            t_render * 1e3,
            (t_render - t_plain) * 1e3,
            t_env * 1e3
        );

        // The after-the-fact check of a generated reply: it re-reads the whole
        // text and looks every named call up in the declarations.
        let prose = prose_words(400);
        let call =
            r#"{"name": "workspace_search_3", "arguments": {"query": "kv cache", "limit": 12}}"#;
        let reply = format!("{prose}\n<tool_call>\n{call}\n</tool_call>\n{prose}");
        let t_check = best_of(|| {
            std::hint::black_box(parse_tool_calls_checked(&reply, Some(&declared)).2);
        });

        println!(
            "   tool check {:.2} ms over a {} KiB reply | stream assembly {:.2} ms resumed, {:.2} ms whole-buffer",
            t_check * 1e3,
            reply.len() / 1024,
            t_stream * 1e3,
            t_whole * 1e3
        );
    }
}
