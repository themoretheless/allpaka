# Serving allpaka models

`allpaka serve` runs one inference owner with bounded admission, model-aware
scheduling, a byte-budgeted prefix cache, and one or more resident GGUF models.

## Reproducible startup

```sh
allpaka serve \
  --model models/qwen3-30b-a3b-Q4_K_M.gguf \
  --bind 127.0.0.1:8099 \
  --max-queued 256 \
  --max-batch 16 \
  --batch-context-tokens 32768 \
  --model-budget-gib 0 \
  --prefix-cache-mib 512
```

Repeat `--model` to make several models available. The model stem is the API
model id exposed by `GET /v1/models`. Startup rejects duplicate ids and rejects
the complete model set before Metal attachment when `--model-budget-gib` is
non-zero and too small.

The typed runtime profile comes from `allpaka.toml`. Without an explicit
configuration, allpaka applies a compatible cached autotune result for the
model and Metal device. An incompatible cache entry is ignored rather than
partially applied.

Autotune results are per workload. `allpaka autotune <gguf> --workload W`
measures the three profiles and keeps the one that serves `W` best:

- `latency` (default) - the highest decode rate;
- `throughput` - the highest rate over a 2 048-token prompt plus a 256-token
  answer, each at its measured rate, with prefill measured on a 512-token chunk;
- `memory` - the least GPU working memory among the profiles whose decode is
  within 10% of the fastest.

`serve` applies the entry for `ALLPAKA_WORKLOAD` (`latency` when unset); a
model tuned for one workload has no entry for another until it is tuned for it.

## System message

When a request carries no system message, `serve` writes the one the model's own
chat template spells out, as llama.cpp does: "You are Qwen, created by Alibaba
Cloud. You are a helpful assistant." for Qwen2.5, SmolLM2's introduction for
SmolLM2, no turn at all for Qwen3. Tool schemas go under the same text. A system
message in the request replaces it, an empty one included.

## Scheduling contract

`--max-queued` bounds accepted work. `--max-batch` and
`--batch-context-tokens` bound each model-aware scheduling decision. The
current batching mode is `model-aware-admission`: requests are grouped fairly
by model and admitted by the inference owner.

Up to four long chat completions for the same model run at once, each in its
own session (a named one, checked out for the run, or a temporary one): the first on the owner thread, the others on
worker threads. They take turns through a FIFO gate at every prefill chunk,
and their decode steps are batched: whichever generation holds the turn runs
one step for every generation then waiting to decode, as one pass over the
weights (`Model::forward_multi`, a captured CUDA graph per set of sessions).
`GET /stats` reports `"kernel_batching": true` for models this covers (dense
attention layers); others decode the waiting steps one after another. On
Qwen2.5-7B, four concurrent requests decode at 10.8-12.2 ms per token each
instead of 16.2 ms taking turns
(`docs/benchmarks/2026-11-14-serve-two-long-7b-rtx5090.md`).

A short chat request does not wait for a long one to finish. Between the
steps of a running generation (each prefill chunk and each decode token),
`serve` looks at the queue; a waiting chat completion for the same model,
without `session_id`, whose prompt plus `max_tokens` is at most a quarter of
the running request's, is served to completion right there in a temporary
session (no prefix cache read or written), and the long generation resumes.
Other requests wait their turn as before.

## Prefix-cache contract

`--prefix-cache-mib` sets one global byte budget. Cache keys are namespaced by
model, so equal token ids from different models cannot alias. Entries contain
the prompt-boundary state required by the architecture and are evicted within
the byte budget. A zero budget disables retention.

`GET /stats` reports `prefix_cache_entries` and `prefix_cache_bytes`. These are
residency measurements, not a claim that every request was a cache hit.

### What inserting into a full cache costs

Every request hands its prompt prefix back to the cache, and an insert that does
not fit evicts until it does. Eviction picks the least-recently-used unpinned
entry with a scan, so the number of entries is the other half of the price; this
note is about the first half, which was the trie.

Indexing prefix edges with a hash table per node meant one allocation per node,
and a rebuild - which eviction triggers repeatedly, because evicting shrinks the
live token count the compaction test measures against - paid that allocation for
every node of every live prefix. Keys are also internal token ids, never client
input, so SipHash was protecting nothing there either.

Both are representation changes only: edges of a node with a single child are
stored inline (`Children::One`), and the forked nodes use a multiply-shift hasher
(`TokenHasher`). Lookups and eviction order are unchanged, and
`insertion_under_eviction` measures the result (release, best of rounds, on a
loaded machine, so read the ratios):

Re-measured against HEAD in a detached worktree, idle machine, same bench:

| cache shape | before | after | insert ratio | lookup before/after |
|---|---|---|---|---|
| 50 entries x 256 tokens | 2.22 ms | 1.7-2.2 ms | 1.2x | 1.5 / 0.7-0.8 us |
| 500 entries x 256 tokens | 8.43 ms | 2.3-3.2 ms | 2.9x | 1.2 / 0.2 us |
| 2000 entries x 256 tokens | 36.7 ms | 9.7-10.0 ms | 3.7x | 1.2 / 0.2 us |
| 2000 entries x 8 tokens | 2.12 ms | 1.4-1.5 ms | 1.5x | - |

The lookup column is the part nobody expected: making a node's single child inline
also made the per-token trie walk cheaper, and that walk is what every request pays
before it prefills.

A first attempt tried to make the rebuild rarer instead of cheaper, by triggering
compaction on wasted nodes accumulated since the last rebuild. That measured
*slower* (34.7 to 63.4 ms): the point of the frequent rebuild is that it keeps the
trie small, and a bloated trie makes every later walk costlier. The trigger was
left exactly as it was.
## Acceleration and fallback

Normal serving follows the selected runtime fallback policy. Benchmark mode is
fail-closed: a requested GPU benchmark is invalid if Metal is unavailable or a
measured phase declines to CPU. Use `allpaka explain --model <model.gguf>` to
see model requirements, backend capabilities, tensor coverage, selected
profile, and exact acceleration decline reasons before serving.

The main introspection endpoints are:

- `GET /health`
- `GET /v1/models`
- `GET /stats`
- `POST /v1/chat/completions`

## Watching a live server

`allpaka watch` polls `/health`, `/v1/models`, `/stats` and `/resources` and
prints the transitions between them: a one-word `phase` plus the conditions that
moved. It reads only those endpoints, changes nothing, and stops with the
process.

```
15:09:27  phase=Ready       health=0ms models=0ms stats=0ms resources=0ms context=0/1 mem=1.2 GiB/uncapped
15:09:28  phase=Generating  Ready -> Generating  +Generating (model lock held 300ms without answering)  health=0ms ...
15:09:29  phase=Ready       Generating -> Ready  -Generating  health=0ms ...
```

The conditions are `Reachable`, `ModelsAdmitted`, `EngineResponsive`,
`ResourcesSampled`, `Generating`, `MemoryHeadroom`, `PrefixCacheResident`. Two
rules decide what they can claim:

* **Which probes can see an outage.** `/health` and `/resources` are answered
  before the model lock, so only they can tell a dead server from a busy one.
  `/v1/models` and `/stats` are dispatched after it: an unanswered probe there
  while the lock is held is the generation, so the condition stays held and
  says "held by the model lock". `--interval-ms` bounds each probe, which is
  what makes a held probe observable at all.
* **Residency is not reuse.** `PrefixCacheResident` reports entries and bytes
  from `/stats`, which is residency (entries held) - not hit
  rate. `MemoryHeadroom` compares `reserved_bytes` to `limit_bytes`, and
  reports `no cap set` when the limit is the `u64::MAX` sentinel `serve` uses
  for an unbudgeted process.

`Generating` comes from two measurements rather than a threshold on absolute
latency: `/stats` waiting several times longer than `/resources` in the same
round (same connection style, same machine, so the ratio is contention), or the
context captured at the end of the last generation advancing between polls. The
measured numbers ride on every printed line so a reader can disagree with the
ratio without reading the source. `--json` emits one object per transition with
the drift lines kept, which the human line omits.

## Images

There is no vision projector in the engine yet, so image parts are refused
rather than ignored. A request whose `content` carries `image_url` (or
`input_image` / `image`) parts gets HTTP 400 with `"code":
"images_unsupported"` before any prefill runs, and no session state is touched.
Text parts of a mixed message are kept: they used to be flattened away together
with the picture, which made a vision message silently arrive empty. Mixed
`content` arrays are parsed for every message, so history that still contains an
image keeps the request rejected until the image is removed.

This is why the body limit above is 16 MiB instead of a fixed 4 MiB - Studio
allows four attachments, about 6 MB before base64 encoding.

The census the vision increments are planned from is:
`allpaka inspect <mmproj>.gguf --mmproj`. It prints the `clip.*` metadata fields
and the tensors grouped by top-level name prefix, and claims nothing beyond what
the file contains.

## Tool calls

With `tools` in the request (ChatML models), a `<tool_call>` block the model
writes is returned in the OpenAI `tool_calls` shape only if it is well formed
**and** fits the declarations: the name is one of the request's tools, the
arguments are a JSON object, and they satisfy the tool's `parameters` schema.
The schema keywords checked are `type`, `properties`, `required`,
`additionalProperties: false`, `items` and `enum`; others are ignored.

A block that fails is not a tool call. Its text stays in `content`, exactly as
a malformed block does, and the choice carries the reasons:

```json
"tool_call_rejections": [
  {"name": "search", "reason": "arguments: missing required `query`"},
  {"name": "rm_rf",  "reason": "tool `rm_rf` was not declared in this request"}
]
```

The field is absent when nothing was refused. With `stream: true` the text is
streamed up to the first `<tool_call>`, then the parsed calls arrive as one
`tool_calls` delta and the refusals as one chunk before the final one. The built-in RAG tool loop never executes a refused call.

Generation is held to the declarations too. Once the model has written
`<tool_call>`, the sampler only accepts tokens that continue

```text
<tool_call>
{"name": "<a declared tool>", "arguments": <a value of its schema>}
</tool_call>
```

so a call cannot name another tool, miss a required argument, add an
undeclared one to a closed object, or stop half-written. Outside a call the
text is free. `tool_choice` forces the matter: `"required"` makes the whole
reply one call to any declared tool, and
`{"type": "function", "function": {"name": "..."}}` one call to that tool;
either without `tools`, or naming an undeclared tool, is a 400, and neither
works with the built-in RAG loop. Inside a call greedy decoding reads the full
logits instead of the on-device argmax, and prompt-lookup drafting pauses.
`enum` is enforced for string members only; schema keywords beyond the six
above leave their value free-form JSON, and the after-the-fact check still
applies. `ALLPAKA_TOOL_GRAMMAR=0` turns the constraint off, and `tool_choice`
with it: the model is then free to answer in text.

### What ranking one constrained token costs

When the token the sampler drew does not fit the open call, the step takes the
strongest piece that does. `Tokenizer::prefix` holds the vocabulary bucketed by
the leading byte of each piece, and the candidate set comes from one of two
shapes:

- a frame with a definite next byte (a fixed span, or one candidate left) takes
  that byte's bucket, so no ranking touches more ids than could ever fit;
- a frame with several bytes due (a string value, a key among many) makes one
  pass over the logits keeping the strongest 256 candidates, the same budget
  `Sampler::TOP_K` uses, and probes them best-first. The total order runs only
  when none of those 256 fits the call.

`crates/allpaka-cli/src/serve/constrain_bench.rs` replays the stage against a
synthetic 152k byte-level vocabulary, with the full-ranking selection kept there
as the spec the fast path is asserted equal to. Best of nine alternating rounds
on a loaded M4 Pro (load average ~200, so the absolute microseconds are skewed
and the ratios are the reportable number):

| state | ranking all ids | bucket / window | ratio |
|---|---|---|---|
| after `<tool_call>` newline | 2.6–3.2 ms | 21–23 µs | 110–138x |
| tool name half-written | 2.6–3.6 ms | 22–29 µs | 122–273x |
| `"arguments": ` open | 2.5–10 ms | 85–345 µs | 24–41x |
| object key written | 2.6–12 ms | 90–408 µs | 25–41x |
| inside a string value | 2.9–15 ms | 154–1030 µs | 9.9–18x |

Depths are measured separately (the top-fitting token parked at rank 1, 64 and
2048): the window covers the first two, the third falls back to the total order,
which costs the same as the reference and no more.

The bucket also closed a correctness hole. The ids of one leading byte are not a
contiguous run in a real byte-level table, and the scan used to assume they
were: it handed the step the single-byte piece and never looked at the
multi-byte spellings after it, so a constrained reply could only grow one byte
at a time wherever `{"`, `,` or a whole word was the better token. That is what
`best_fitting_matches_a_full_ranking_of_the_vocabulary` pins down, and it fails
the moment a bucket is truncated again.

### What the rest of a request costs

`crates/allpaka-cli/src/serve/request_bench.rs` measures the other CPU stages a
request pays, on generated agent-shaped traffic (best of nine rounds; a foreign
build was running, so ratios are the reportable number):

| traffic | body | prompt | serde parse | render | schema part of render | env probe | tool check |
|---|---|---|---|---|---|---|---|
| 4 turns, 12 tools | 21 KiB | 20 KiB | 0.04 ms | 0.03 ms | 0.02 ms | 0.1 µs | <0.01 ms |
| 24 turns, 40 tools | 100 KiB | 96 KiB | 0.15 ms | 0.10 ms | 0.08 ms | 0.1 µs | <0.01 ms |
| 64 turns, 40 tools | 220 KiB | 211 KiB | 0.22 ms | 0.12 ms | 0.08 ms | 0.1 µs | <0.01 ms |

Under half a millisecond for a whole 220 KiB request, against a generation that
takes hundreds of milliseconds at least: these stages are **not** worth
optimizing, and the `ALLPAKA_TOOL_GRAMMAR` probe per request is 0.1 µs of that.
Recorded so the next pass does not rediscover them.

The streamed reply is different, because work there repeats per token:
`emit_incremental_sse` re-decodes the bytes that arrived and re-locates the
first `<tool_call>` tag in the whole buffer it has accumulated so far. That is
linear in the bytes so far, hence quadratic over a reply. It now takes the byte
the stream already sent and resumes from there: a tag cannot begin below it,
because those bytes went out as text, and text goes out only past a clean scan.
The last ten bytes are re-checked so a tag straddling the boundary is still
caught, and the harness asserts the resumed answer equals the whole-buffer one
at every token of a 7 000-token reply.

| reply | resumed scan | whole-buffer scan | us/token |
|---|---|---|---|
| 8 KiB | 0.04 ms | 0.21 ms | 0.08 vs 0.47 |
| 32 KiB | 0.15 ms | 1.85 ms | 0.08 vs 1.02 |
| 128 KiB | 0.55 ms | 29.36 ms | 0.08 vs 4.03 |

Flat per token instead of growing: 53× on a 128 KiB answer, and the cost
no longer depends on how much has already been streamed. A pathological
multi-megabyte reply used to burn seconds of CPU in this one line.

Two things stay open, both recorded rather than guessed at. `append_valid_utf8`
rebuilds the whole decoded string when it meets a genuinely invalid sequence,
so a stream that keeps producing them is quadratic again; it is rare enough that
no agent traffic in the logs has shown it. And prompt rendering is cheap
(0.12 ms for a 211 KiB conversation) while prompt *tokenization* is not
measurable on this machine at all: there is no GGUF on disk, so any number for
it would be invented. That stage needs an A/B against real weights before it
earns a card.

### What the tokenizer costs, and what it now costs less of

This area was first measured and found unremarkable, then measured properly and
turned out to hold a card. The difference was the fixture: a synthetic vocabulary
whose merges never fire makes `encode` walk a nearly empty queue, so the first
number (24 MB/s) described a program that never runs. the `fixture` module in
`crates/allpaka-model/src/tokenizer.rs` now builds pieces the way BPE does -
joining shorter pieces into the words of a corpus - so the merge queue is actually
used (43 KiB of prose becomes 18 200 tokens).

Measured with the same bench, same machine, nine rounds, before and after:

Baseline re-taken at HEAD in a detached worktree with its own target dir, on an idle
machine, same bench:

| stage | before | after | ratio |
|---|---|---|---|
| encode 43 KiB of prose | 1.84 ms (24 MB/s) | 0.53 ms (81-106 MB/s) | 3.5x |
| tokenizer load, 152k vocabulary | 45.0 ms | 29.8-13.9 ms | 1.5x, unstable |

The load arm moved enough between runs (1.5x against 2.4x earlier) to say plainly that
it is not the reason this change stays: allocator and page-cache effects dominate a
152k-string build, and the numbers do not repeat closely enough to quote a ratio.
Tokenization speed is the part that repeats.

Three changes, each measured on its own. Internal tables - the merge map, the
vocabulary index, the prefix trie edges - are keyed by ids and strings the engine
made itself, so they use a multiply-shift hasher instead of SipHash
(`id_hash.rs`, shared with the prefix cache). The per-position tables of a segment
(previous, next, span end) moved from three `Vec<usize>` into one `Vec<[u32; 3]>`.
And the workspace is reused across the thousands of whitespace segments of a
prompt instead of allocating three vectors per segment - that one was worth 1.7x
by itself, which is the clearest sign of what the cost actually was.

A fourth attempt was reverted: shrinking the queue entry from a six-field tuple to
a rank plus two positions, re-reading the pair on pop. It measured slower
(0.85 to 1.01 ms), because a stale entry then costs a hash lookup instead of two
integer compares. The stored symbols stay.

The rewritten position tables and the reused workspace are pinned by
`encode_follows_the_merge_table_across_segments`, a small vocabulary with known
merges that asserts exact ids across several segments; dropping the workspace reset
makes it fail, which is the behaviour the reuse could have broken.

The clearest place that cost showed up was the inline-completion endpoint
`POST /v1/prompt/predict`, which the editor calls as the user types. It rebuilt its
n-gram pool by tokenizing every message of the conversation on every request -
measured on a 62 KiB conversation: 7.11 ms per call against 0.03 ms for the actual
draft search. Consecutive calls differ by a few typed characters, so the pool build
now keeps a per-thread memo of message text to tokens and reuses every unchanged
message: 0.04 ms for the same pool (179x on a real merge table, 17x on the
merge-free test tokenizer). The memo is tagged with the tokenizer that filled it, so
two models served from one process cannot read each other's ids.

`memoized_encoding_equals_a_fresh_one` and `memo_never_crosses_tokenizers` hold the
exact-pool and no-cross-talk properties; `pool_memo_stage` re-measures the ratio.

Prompt tokenization at 106 MB/s is about 2 ms for a 220 KiB agent prompt; the load
cost is per model, against seconds of weight prewarm. Neither is now a target.

## Results of this optimization pass (all numbers verified against HEAD)

Method, once, so no row below has to repeat it: release builds, synthetic fixtures and
workloads (no model file exists on this machine), best of 5-9 alternating rounds with
the arm order swapped so cache warmth favours neither, a control arm to expose drift,
and baselines re-taken from a detached git worktree at HEAD with its own target dir.
Numbers measured on a loaded machine earlier in the pass were re-measured on an idle one
and corrected; the trace card lost most of its headline that way.

| stage | before | after | verified ratio | guard |
|---|---|---|---|---|
| constrained decode selection | 2.4-3.8 ms/token | 18-213 us/token | 13-135x | CI test on selection equality; bucket truncation fails it |
| streamed reply assembly | quadratic, 4.03 us/token at 128 KiB | flat 0.08 us/token | 53x per reply | harness asserts resumed equals whole-buffer per token |
| per-step compaction guard | 0.08-4.79 ms/step | 0.001-0.009 ms | 143-560x | CI test on estimate parity |
| live trace flush | 0.12-4.39 ms/span, growing | flat 0.01 ms/span | 4.8-58x | CI test that coalescing loses no span |
| prompt tokenization | 24 MB/s | 81-106 MB/s | 3.5-4.4x | CI test on exact ids, mutation-checked |
| prefix cache insert under eviction | 36.7 ms | 6.7-9.7 ms | 3.7-5.4x | existing lease and trie-bound tests |
| prefix cache lookup | 1.2 us | 0.2 us | 6x | same |
| inline-completion pool rebuild | 7.11 ms | 0.04 ms | 179x | CI test on exact pool equality |
| memory recall scan | 8.3-8.7 ms | 4.0-4.3 ms | 1.9-2.1x | CI test that the newest version is served |

Rejected after measuring, each recorded where it was found: a 16-candidate window
(0.9x), a rarer trie rebuild (1.8x slower), three allocation-free substring searches
(0.06-0.12x on misses), buffer reuse in the session serializer (1.2x), a smaller merge
queue entry (15% slower), and buffer reuse in the grammar probe (no change).

Two further 3x-class wins exist and both need an owner decision rather than measurement:
coalescing the per-message durable save (worth about 10 ms per message off the session
mutex, at the cost of one snapshot of crash window), and trusting file metadata in the
verified store (worth 2.1x to 4.3x in the memory scan, against a documented integrity
choice).

## Request lifetime and sessions

HTTP admission continues while inference runs. Readers are limited to 16, with
five-second socket timeouts, a 30-second deadline for the whole request, a
64 KiB header limit and a 16 MiB body limit (`ALLPAKA_MAX_BODY_MIB`,
1..1024, default 16). Queue exhaustion returns
HTTP 429. Inference remains owned by one thread.

Admission: a POST with a body must be `Content-Type: application/json` (415
otherwise). No CORS headers are sent, and a request whose `Origin` differs
from its `Host` gets 403. On a loopback bind the `Host` header must name a
loopback host with the bound port (403 otherwise), which blocks DNS
rebinding. With `ALLPAKA_API_KEY` set, every route except `/health` needs
`Authorization: Bearer <key>` (401 otherwise); `allpaka client` sends it from
the same variable. `POST /v1/launch` only accepts a path listed by
`GET /v1/catalog`.

Chat requests may specify `request_id` (ASCII letters, digits, `-` or `_`, at
most 128 bytes), `timeout_ms` (1..600000, default 120000), and `session_id`
(non-empty string of at most 128 bytes). Active request ids must be unique.

`POST /v1/requests/{request_id}/cancel` cancels a queued or running request.
Cancellation and deadlines are checked between prefill chunks and decode
steps. An already submitted GPU command is allowed to finish. Before SSE
starts, interruption returns HTTP 408; during SSE it emits an error event and
`[DONE]`. Completion removes the request registration.

A model retains at most four named sessions. Idle sessions expire after ten
minutes and are collected on the next model request. A session is checked
out for the whole of a request, so requests for different sessions run side
by side, and a request for a session another request is using waits for it
(`scripts/check-named-sessions.py`). A request without
`session_id` has independent KV state. Named sessions are scoped to the model
and reuse their own state. The service has no tenant authentication; expose it
only to trusted clients or place an authenticating proxy in front of it.

The combined prompt and generation reservation must fit 16384 tokens.
`usage.prompt_tokens_details.cached_tokens` reports reused prompt tokens.
Run `python3 scripts/test-serving-controls.py` with the local small Qwen model
to exercise isolation, reuse, cancellation, deadlines and recovery.

## Shared memory admission

`--memory-budget-mib N` limits the combined reservations for mapped model
weights, the complete configured prefix-cache capacity, and live session
KV/SSM storage plus a conservative RoPE growth allowance. Zero means unlimited.
The existing `--model-budget-gib` and `--prefix-cache-mib` limits still apply.
For example, use `--memory-budget-mib 32768 --prefix-cache-mib 256` to set a
32 GiB admission limit with a 256 MiB cache reservation.

Reservations precede session allocation, remain charged while named sessions
are retained, and account for old/new buffer overlap during replacement.
Insufficient request capacity returns HTTP 429 before streaming; startup fails
if model weights and cache capacity alone exceed the limit. `/stats` exposes
`memory_admission.limit_bytes`, `reserved_bytes`, and `peak_reserved_bytes`.
These are reservation counters, not measured RSS, and this is not a hard
process memory cap. The same block states the boundary:

- `admitted` - what counts against `limit_bytes`: model weights, prefix cache
  capacity and session KV/SSM/RoPE storage;
- `reported_only` - `gpu_arena_bytes`, the GPU scratch arenas, shown (and added
  into `effective_used_bytes`) but never the reason for a 429;
- `not_counted` - CPU scratch, model-side auxiliary allocations, HTTP buffers
  and other process overhead;
- `hard_cap: false`.

Validation: `python3 scripts/test-serving-memory.py` exercises actual memory
rejection, reservation release, and a successful request after rejection.

Reverted on measurement, recorded so it is not retried blind: the candidate scan
copies the open call once per candidate, and the copy reallocates the buffers inside
its frames. Replacing that with a restore that reuses them - about 130 lines over
`Frame` and `Call` - left the numbers where they were (envelope 18 us/token before and
after, the free-text states by a hair worse), so it came out. The copies were never
the cost of the stage; ranking and probing were, and those are already addressed.
