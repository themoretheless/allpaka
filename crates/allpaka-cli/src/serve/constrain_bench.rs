//! CPU A/B for the per-token work of a grammar-constrained decode step.
//!
//! The GPU benches in `allpaka-backend` cannot see this stage: it sits between
//! the logits read-back and the next forward pass, so it is serial with the
//! model. `sampler.rs` records that ranking the whole 152k vocabulary costs
//! about 3 ms per token and avoids it with a bounded heap, while the
//! constrained path ranked it in full for every token whose sampled pick did
//! not fit the open tool call.
//!
//! The harness replays that stage against a synthetic byte-level vocabulary, so
//! no weights are needed, and compares the shipped selection with the reference
//! it replaced. That reference stays here as the spec the fast path must match.
//!
//! ```sh
//! cargo test -p allpaka-cli --bins --locked --release constrain_bench -- --ignored --nocapture
//! ```

use crate::serve::tool_grammar::{Scan, ToolChoice, ToolGrammar};
use allpaka_model::tokenizer::PrefixIndex;
use serde_json::{json, Value};
use std::time::Instant;

/// Qwen and GLM byte-level vocabulary size.
const VOCAB: usize = 151_936;
/// Rows per scenario, one row per decode step.
const ROWS: usize = 48;
/// How deep the top-fitting token sits in the ranking. A frame that accepts
/// nearly everything answers at depth 1 in practice; a frame narrowed to one
/// letter or a fixed byte refuses thousands of tokens before one fits, so both
/// ends are measured rather than assumed.
const DEPTHS: [usize; 3] = [1, 64, 2_048];
/// Stop tokens of the templates, with the end-of-sequence id beside them.
const STOPS: [u32; 2] = [7, 151_645];

/// A newline, kept out of the literals so the source needs no escapes.
fn newline() -> String {
    char::from(10).to_string()
}

/// JSON shapes without escapes in the source: `@` is a quote, `~` a newline. A
/// quote placeholder that never appears inside a payload matters: `q` also
/// stands in the tool property `query` and silently corrupts the prefix.
fn shape(text: &str) -> String {
    let quote = char::from(34);
    let newline = char::from(10);
    let body = text.replace('@', &quote.to_string());
    body.replace('~', &newline.to_string())
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// The byte alphabet byte-level BPE maps pieces into: printable ASCII, where
/// almost every real piece lives, plus a newline and a tab.
fn alphabet() -> Vec<u8> {
    let mut out: Vec<u8> = (0x20u8..0x7f).collect();
    out.push(10);
    out.push(9);
    out
}

/// Synthetic vocabulary: every raw byte as its own piece, then random printable
/// pieces. Only the first-byte histogram matters to the prefilter, and this
/// matches the real shape of 256 single-byte pieces with the rest multi-byte.
fn vocab() -> Vec<Box<[u8]>> {
    let alpha = alphabet();
    let mut out: Vec<Box<[u8]>> = (0u32..256).map(|b| vec![b as u8].into()).collect();
    let mut fill = 0usize;
    while out.len() < VOCAB {
        let h = mix((fill as u64 * 0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678);
        fill += 1;
        let len = 2 + (h >> 40) as usize % 3;
        let mut piece = Vec::with_capacity(len);
        for k in 0..len {
            let mut byte =
                alpha[(mix(h ^ ((k as u64) * 0x2545_f491_4f6c_dd1d)) >> 11) as usize % alpha.len()];
            // Newlines are rare inside a real piece, so keep the bulk on the
            // printable range where a mask has something to prune.
            if byte < 0x20 {
                byte = b'a' + (byte & 7);
            }
            piece.push(byte);
        }
        out.push(piece.into());
    }
    out
}

/// The request's declarations: a dozen tools with closed property lists, enums,
/// arrays and a nested object, which is the shape an agent harness sends.
fn tools() -> Vec<Value> {
    (0..12)
        .map(|i| {
            json!({"type": "function", "function": {
                "name": format!("tool_number_{i}"),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "mode": {"enum": ["exact", "fuzzy", "regex"]},
                        "tags": {"type": "array", "items": {"type": "string"}},
                        "score": {"type": "number"},
                        "deep": {"type": "boolean"},
                        "nested": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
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

/// How far into a call a step sits, narrowest constraint first. The prefix
/// leaves an open frame where the token the sampler drew does not fit, so the
/// fallback ranking is what runs.
const SCENARIOS: [(&str, &str); 5] = [
    ("envelope", ""),
    ("tool-name", "{@name@: @tool_numbe"),
    ("arguments-open", "{@name@: @tool_number_7@, @arguments@: "),
    ("key", "{@name@: @tool_number_7@, @arguments@: {@query@"),
    (
        "string-value",
        "{@name@: @tool_number_7@, @arguments@: {@query@: @rust ",
    ),
];

/// Grammar over `tools` after the prefix of `scenario` is committed. The tool
/// list is leaked so the borrowed schema outlives the rows.
fn grammar_for(tools: &'static [Value], scenario: &str, named: bool) -> ToolGrammar<'static> {
    let tail = SCENARIOS
        .iter()
        .find(|(name, _)| *name == scenario)
        .map(|(_, tail)| *tail)
        .unwrap_or_default();
    let choice = if named {
        ToolChoice::Named("tool_number_7".into())
    } else {
        ToolChoice::Required
    };
    let mut grammar = ToolGrammar::new(tools, choice);
    grammar.feed(b"<tool_call>");
    grammar.feed(newline().as_bytes());
    grammar.feed(shape(tail).as_bytes());
    grammar
}

/// Which pieces the open call accepts, id by id. The rows below are built from
/// this so the token the scan stops on is the one a real step stops on.
fn fits_set(grammar: &ToolGrammar<'_>, pieces: &[Box<[u8]>]) -> Vec<bool> {
    (0..VOCAB).map(|t| grammar.allows(&pieces[t])).collect()
}

/// One logit row whose strictly descending ranking has the *top-fitting* token
/// at `depth`: everything above it is refused by the grammar, so the
/// reference walks `WINNER_RANK` probes and the fast path only the survivors
/// above it. Shuffled per `salt` so neither arm sees the same layout twice.
fn row(fits: &[bool], salt: u64, depth: usize) -> Vec<f32> {
    let mut order: Vec<u32> = (0..VOCAB as u32).collect();
    for i in (1..order.len()).rev() {
        let j = (mix(salt ^ i as u64) % (i as u64 + 1)) as usize;
        order.swap(i, j);
    }
    let Some(at) = order.iter().position(|&t| fits[t as usize]) else {
        unreachable!("rows are only built when something fits");
    };
    let winner = order.remove(at);
    let (ok, bad): (Vec<u32>, Vec<u32>) = order.into_iter().partition(|&t| fits[t as usize]);
    let head = depth - 1;
    // One descending sweep: the refusals above the winner, the winner itself,
    // then everything the call accepts below it.
    let sweep = bad
        .iter()
        .take(head)
        .chain(std::iter::once(&winner))
        .chain(bad.iter().skip(head))
        .chain(ok.iter());
    let mut logits = vec![0.0f32; VOCAB];
    for (rank, &token) in sweep.enumerate() {
        logits[token as usize] = 40.0 - rank as f32 * 0.002_5;
    }
    logits
}

/// What `run_inference` did: rank the entire vocabulary by logit, then probe in
/// that order until a piece fits. The reference the fast path must match.
fn reference_select(
    grammar: &ToolGrammar<'_>,
    logits: &[f32],
    pieces: &[Box<[u8]>],
    scratch: &mut Vec<u8>,
) -> Option<u32> {
    let mut ranked: Vec<u32> = (0..logits.len() as u32).collect();
    ranked.sort_unstable_by(|a, b| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then_with(|| a.cmp(b))
    });
    ranked.into_iter().find(|&token| {
        if STOPS.contains(&token) {
            return grammar.may_stop();
        }
        scratch.clear();
        if let Some(piece) = pieces.get(token as usize) {
            scratch.extend_from_slice(piece);
        }
        grammar.allows(scratch)
    })
}

/// The shipped selection, timed against the reference above.
fn fast_select<'a>(
    grammar: &ToolGrammar<'a>,
    logits: &[f32],
    pieces: &[Box<[u8]>],
    prefix: &PrefixIndex,
    first: &[u8],
    scan: &mut Scan<'a>,
) -> Option<u32> {
    grammar.best_fitting(logits, prefix, first, pieces, &STOPS, scan)
}

/// Time each arm over the same rows, alternating which runs first so cache
/// warming favours neither, and keep the best round for each. Every result is
/// black-boxed: without it the reference arm is pure and LLVM removes it whole.
fn ab<'a>(
    rows: &[Vec<f32>],
    grammar: &ToolGrammar<'a>,
    pieces: &[Box<[u8]>],
    prefix: &PrefixIndex,
    first: &[u8],
    control: bool,
) -> (f64, f64) {
    let mut scan = Scan::default();
    let mut ref_best = f64::MAX;
    let mut other_best = f64::MAX;
    for round in 0..ROUNDS {
        // Each arm gets its own reused probe buffer so the closures can hold
        // the borrows at once and neither arm warms the other's allocation.
        let mut scratch_r = Vec::new();
        let mut scratch_o = Vec::new();
        let mut run_reference = || {
            let t = Instant::now();
            for logits in rows {
                std::hint::black_box(reference_select(grammar, logits, pieces, &mut scratch_r));
            }
            t.elapsed().as_secs_f64()
        };
        let mut run_other = || {
            let t = Instant::now();
            if control {
                for logits in rows {
                    std::hint::black_box(reference_select(grammar, logits, pieces, &mut scratch_o));
                }
            } else {
                for logits in rows {
                    std::hint::black_box(fast_select(
                        grammar, logits, pieces, prefix, first, &mut scan,
                    ));
                }
            }
            t.elapsed().as_secs_f64()
        };
        let (r, o) = if round % 2 == 0 {
            (run_reference(), run_other())
        } else {
            let o = run_other();
            (run_reference(), o)
        };
        ref_best = ref_best.min(r);
        other_best = other_best.min(o);
    }
    (ref_best, other_best)
}

const ROUNDS: usize = 9;

#[test]
#[ignore = "CPU A/B for the constrained decode stage"]
fn constrained_selection_stage() {
    let pieces = vocab();
    let first: Vec<u8> = pieces.iter().map(|p| p[0]).collect();
    let prefix = PrefixIndex::from_first_bytes(&first);
    let table: &'static [Value] = Box::leak(tools().into_boxed_slice());
    println!("vocab {VOCAB}, rows {ROWS}, rounds {ROUNDS}, depths {DEPTHS:?}");
    for (name, _) in SCENARIOS {
        for (choice, named) in [("required", false), ("named", true)] {
            let grammar = grammar_for(table, name, named);
            // The states must be the ones the sampler reaches: an open call
            // under constraint whose accepted continuations are a thin slice of
            // the vocabulary.
            assert!(grammar.constraining(), "{name}/{choice}: call is not open");
            let fits = fits_set(&grammar, &pieces);
            let fitting: Vec<usize> = (0..VOCAB).filter(|&t| fits[t]).collect();
            assert!(!fitting.is_empty(), "{name}/{choice}: nothing fits");

            // Soundness of the prefilter: a piece the call accepts may not start
            // with a byte the grammar refuses on its own.
            for t in (0..VOCAB).step_by(61) {
                if grammar.allows(&pieces[t]) {
                    assert!(
                        grammar.allows(&[first[t]]),
                        "{name}/{choice}: token {t} fits but its first byte does not"
                    );
                }
            }

            for &depth in &DEPTHS {
                let rows: Vec<Vec<f32>> =
                    (0..ROWS).map(|r| row(&fits, r as u64 + 7, depth)).collect();

                // Equivalence: the same token on every row, and it is the token
                // the row parked at `depth`.
                let mut scratch = Vec::new();
                let mut scan = Scan::default();
                for logits in &rows {
                    let want = reference_select(&grammar, logits, &pieces, &mut scratch);
                    let got = fast_select(&grammar, logits, &pieces, &prefix, &first, &mut scan);
                    assert_eq!(want, got, "{name}/{choice}@{depth}: selection drifted");
                    assert!(
                        want.is_some_and(|t| fitting.contains(&(t as usize))),
                        "{name}/{choice}@{depth}: the pick does not fit"
                    );
                }

                let (r, f) = ab(&rows, &grammar, &pieces, &prefix, &first, false);
                let (r2, _) = ab(&rows, &grammar, &pieces, &prefix, &first, true);
                println!(
                    "{name}/{choice}@{depth}: reference {:.0} us/token, control {:.0} (drift {:+.1}%), fast {:.0} -> {:.1}x",
                    r * 1e6 / ROWS as f64,
                    r2 * 1e6 / ROWS as f64,
                    (r2 - r) * 100.0 / r,
                    f * 1e6 / ROWS as f64,
                    r / f,
                );
            }
        }
    }
}
