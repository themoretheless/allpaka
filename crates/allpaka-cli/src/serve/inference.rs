//! One generation request end to end: prompt prefill with prefix-cache reuse,
//! the sampling loop, and incremental or final delivery of the completion.

use super::*;

use super::session::resident_prefix_snapshot;

/// Shared prefix/SSM session alignment, chunked `forward_batch` prefill, and
/// `PrefixCache` snapshot insertion used by both `prewarm_prompt` and `run_inference`.
pub(super) fn prefill_prompt(
    context: &mut InferenceContext<'_>,
    prompt: &[u32],
    max_tokens: usize,
    need_logits: bool,
) -> Result<PrefillOutcome> {
    let model = context.model;
    let chat = &mut *context.chat;
    let prefixes = &mut *context.prefixes;
    let prefix_namespace = context.prefix_namespace;

    let mut common = chat
        .tokens
        .iter()
        .zip(prompt)
        .take_while(|(a, b)| **a == **b)
        .count();
    let mut logits: Vec<f32> = Vec::new();
    let mut cached_logits: Option<Arc<[f32]>> = None;
    let mut skip_prefill = false;

    if prompt.len() + max_tokens + 1 > chat.session.capacity() {
        chat.reset(model, prompt.len() + max_tokens + 1)?;
        chat.tokens.clear();
        common = 0;
    } else if chat.session.ssm.is_some() {
        // Recurrent state cannot be rewound by truncating KV. Restore the
        // deepest checkpoint backed by KV in this session, then replay the suffix.
        if common == prompt.len() {
            if let Some(snap) = exact_prefix_snapshot(prefixes, prefix_namespace, prompt)
                .filter(|snap| snap.ssm_state.is_some())
            {
                if common == chat.tokens.len() {
                    cached_logits = Some(Arc::clone(&snap.logits));
                    skip_prefill = true;
                }
            } else if !need_logits && common == chat.tokens.len() {
                return Ok(PrefillOutcome {
                    common,
                    prefill_secs: 0.0,
                    cached_logits: None,
                });
            }
        }
        if !skip_prefill && (common < chat.tokens.len() || common == prompt.len()) {
            let snapshot = resident_prefix_snapshot(prefixes, prefix_namespace, &prompt[..common]);
            if let Some((snap, state)) = snapshot
                .as_ref()
                .and_then(|snap| snap.ssm_state.as_ref().map(|state| (snap, state)))
            {
                if let Some(ssm) = chat.session.ssm.as_mut() {
                    ssm.restore(state);
                }
                common = snap.tokens;
                chat.session.truncate(common);
                chat.tokens.truncate(common);
                if common == prompt.len() {
                    cached_logits = Some(Arc::clone(&snap.logits));
                    skip_prefill = true;
                }
            } else {
                chat.reset(model, prompt.len() + max_tokens + 1)?;
                common = 0;
            }
        }
    } else {
        if common == prompt.len() {
            if let Some(snap) = exact_prefix_snapshot(prefixes, prefix_namespace, prompt) {
                cached_logits = Some(Arc::clone(&snap.logits));
                skip_prefill = true;
            } else {
                common = common.saturating_sub(1);
            }
        }
        chat.session.truncate(common);
        chat.tokens.truncate(common);
    }

    let prefill_chunk = model.prompt_chunk_size();
    let t0 = std::time::Instant::now();
    crate::airbug::span("prefill", || -> Result<()> {
        if !skip_prefill {
            let chunks: Vec<&[u32]> = prompt[common..].chunks(prefill_chunk).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                context.control.check()?;
                let is_last = idx + 1 == chunks.len();
                if is_last && need_logits {
                    logits = model.forward_batch(chunk, &mut chat.session)?;
                } else {
                    model.forward_batch_kv_only(chunk, &mut chat.session)?;
                }
                chat.tokens.extend_from_slice(chunk);
                if let Some(interrupt) = context.interrupt {
                    let running = prompt.len() + max_tokens;
                    interrupt(
                        model,
                        context.tok,
                        context.template,
                        &chat.memory.budget(),
                        running,
                        false,
                    );
                }
            }
        }
        Ok(())
    })?;
    let prefill_secs = t0.elapsed().as_secs_f64();

    if !logits.is_empty() {
        let ssm_state = chat.session.ssm.as_ref().map(|ssm| ssm.snapshot());
        let shared_logits: Arc<[f32]> = Arc::from(std::mem::take(&mut logits));
        let value_bytes = shared_logits.len() * size_of::<f32>()
            + ssm_state
                .as_ref()
                .map_or(0, |state| state.len() * size_of::<f32>());
        cached_logits = Some(Arc::clone(&shared_logits));
        prefixes.insert(
            prefix_key(prefix_namespace, prompt),
            PrefixSnap {
                tokens: prompt.len(),
                ssm_state,
                logits: shared_logits,
            },
            value_bytes,
        );
    }

    Ok(PrefillOutcome {
        common,
        prefill_secs,
        cached_logits,
    })
}

/// Speculatively prefill `messages` into the active session and `PrefixCache`
/// while the user is still typing, reducing Time-To-First-Token (TTFT) on submit.
pub(super) fn prewarm_prompt(
    context: &mut InferenceContext<'_>,
    messages: &[(String, String)],
    reserve_tokens: usize,
) -> Result<(usize, usize)> {
    context.control.check()?;
    let prompt = context.template.prompt(context.tok, messages)?;
    let max_tokens = reserve_tokens.min(MAX_NEW_TOKENS);
    if prompt.is_empty()
        || prompt.len().saturating_add(max_tokens).saturating_add(1) > SESSION_TOKENS
    {
        return Ok((0, 0));
    }

    let outcome = prefill_prompt(context, &prompt, max_tokens, false)?;
    Ok((prompt.len().saturating_sub(outcome.common), outcome.common))
}

pub(super) fn emit_incremental_sse(
    stream: &mut TcpStream,
    raw_bytes: &[u8],
    decoded_bytes: &mut usize,
    complete_buf: &mut String,
    emitted_len: &mut usize,
    parse_tools: bool,
    tokens_generated: usize,
) -> Result<()> {
    append_valid_utf8(raw_bytes, decoded_bytes, complete_buf, 0);
    let complete = if parse_tools {
        &complete_buf[..stream_safe_len(complete_buf, *emitted_len)]
    } else {
        complete_buf.as_str()
    };
    if complete.len() > *emitted_len {
        let delta = &complete[*emitted_len..];
        let chunk = json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": delta}}],
            "tokens_generated": tokens_generated,
        });
        write_sse_event(stream, &chunk)?;
        *emitted_len = complete.len();
    }
    Ok(())
}

/// Emit the first token immediately. Then estimate how many steps fit
/// between two streaming updates and scheduler polls, aiming for 20 ms.
fn greedy_window(done: usize, remaining: usize, elapsed: std::time::Duration) -> usize {
    let estimate = (20_000 * done as u128) / elapsed.as_micros().max(1);
    (estimate.clamp(1, 6) as usize).min(remaining)
}

pub(super) fn run_inference(
    context: &mut InferenceContext<'_>,
    request: GenerationRequest<'_>,
) -> Result<CompletionResult> {
    context.control.check()?;
    let GenerationRequest {
        messages,
        max_tokens,
        temperature,
        top_p,
        repeat_penalty,
        parse_tools,
        tool_specs,
        tool_choice,
        prediction_tokens,
        prompt_lookup_k,
        mut stream,
        emit_done,
        stream_open,
    } = request;
    let prompt = context.template.prompt(context.tok, messages)?;
    anyhow::ensure!(
        max_tokens <= MAX_NEW_TOKENS
            && prompt.len().saturating_add(max_tokens).saturating_add(1) <= SESSION_TOKENS,
        "request exceeds the {MAX_NEW_TOKENS}-token generation limit"
    );
    let stops = context.template.stop_tokens(context.tok);
    let mut sampler = Sampler::new(temperature, top_p, repeat_penalty);
    // Greedy without a repeat penalty can take the on-GPU argmax: one word
    // read back per token instead of the whole vocabulary.
    let greedy = temperature <= 0.0 && repeat_penalty == 1.0;

    let PrefillOutcome {
        common,
        prefill_secs,
        mut cached_logits,
    } = prefill_prompt(context, &prompt, max_tokens, true)?;
    let mut logits: Vec<f32> = Vec::new();

    let model = context.model;
    let tok = context.tok;
    let template = context.template;
    let chat = &mut *context.chat;

    let streaming = stream.is_some();
    let think_prefix = template.think_prefix();
    if streaming {
        if !stream_open {
            write_sse_headers(stream.as_mut().unwrap())?;
            context.control.start_stream();
        }
        // The primed `<think>\n` is part of the reply text but not of the
        // generated token stream; send it ahead of the first real delta.
        if !think_prefix.is_empty() {
            write_sse_event(
                stream.as_mut().unwrap(),
                &json!({
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": think_prefix}}],
                }),
            )?;
        }
    }

    let t1 = std::time::Instant::now();
    let mut generated = Vec::with_capacity(max_tokens);
    let mut raw_bytes = Vec::with_capacity(max_tokens * 4);
    let mut complete_buf = String::with_capacity(if streaming { max_tokens * 4 } else { 0 });
    let mut decoded_bytes = 0usize;
    let mut emitted_len = 0usize;
    let mut finish = "length";
    let mut greedy_next: Option<u32> = None;
    let use_pld = prompt_lookup_k > 0;
    // Draft length follows acceptance; at k=0 the step below decodes plainly
    // and only advances the controller's cooldown.
    let mut adapt = allpaka_model::speculate::AdaptiveK::new(prompt_lookup_k);
    // Holds a tool call the model writes to the request's declarations.
    // `ALLPAKA_TOOL_GRAMMAR=0` leaves generation free and the finished call to
    // the check in `parse_tool_calls_checked`.
    let mut grammar = tool_specs
        .filter(|_| parse_tools && std::env::var("ALLPAKA_TOOL_GRAMMAR").as_deref() != Ok("0"))
        .map(|tools| ToolGrammar::new(tools, tool_choice));
    let mut token_bytes: Vec<u8> = Vec::new();
    // Workspace for the constrained token scan, kept warm across steps.
    let mut scan = Scan::default();
    let interrupt = context.interrupt;
    crate::airbug::span("decode", || -> Result<()> {
        while generated.len() < max_tokens {
            context.control.check()?;
            if let Some(interrupt) = interrupt {
                let running = prompt.len() + max_tokens;
                interrupt(model, tok, template, &chat.memory.budget(), running, true);
            }
            if grammar.as_ref().is_some_and(ToolGrammar::must_stop) {
                finish = "stop";
                break;
            }
            let constrained = grammar.as_ref().is_some_and(ToolGrammar::constraining);
            let next = match greedy_next.take() {
                Some(t) => {
                    // An on-device argmax arrived while a call is open (a
                    // speculative round ran into one). Without logits there is
                    // nothing to choose from, so the call goes unconstrained
                    // and is checked when it is finished.
                    if constrained {
                        grammar = None;
                    }
                    t
                }
                None => {
                    let active_logits = cached_logits.take();
                    let slice = active_logits.as_deref().unwrap_or(&logits);
                    let picked = sampler.pick(slice, &chat.tokens);
                    match grammar.as_ref().filter(|_| constrained) {
                        None => picked,
                        Some(rules) => {
                            let mut fits = |token: u32| {
                                if stops.contains(&token) {
                                    return rules.may_stop();
                                }
                                token_bytes.clear();
                                tok.append_token_bytes(token, &mut token_bytes);
                                rules.allows(&token_bytes)
                            };
                            if fits(picked) {
                                picked
                            } else {
                                // The most likely token the call allows, found
                                // without ranking the whole vocabulary.
                                match rules.best_fitting(
                                    slice,
                                    tok.prefix(),
                                    tok.first_bytes(),
                                    tok.piece_table(),
                                    &stops,
                                    &mut scan,
                                ) {
                                    Some(token) => token,
                                    None => {
                                        // No token continues the call: leave it
                                        // to the model and to the final check.
                                        grammar = None;
                                        picked
                                    }
                                }
                            }
                        }
                    }
                }
            };
            if stops.contains(&next) {
                finish = "stop";
                break;
            }
            let remaining = max_tokens - generated.len();
            // No drafting inside a call: drafted tokens are not offered to
            // the grammar one by one.
            let k = if constrained {
                0
            } else {
                adapt.k().min(remaining.saturating_sub(1))
            };
            if use_pld && k == 0 {
                adapt.record(0, 0);
            }
            let round = if use_pld && k > 0 {
                super::interleave::pass_turn();
                let mut spec = allpaka_model::speculate::PromptLookupSpeculator {
                    model,
                    session: &mut chat.session,
                    k,
                    ngram_min: if prediction_tokens.is_empty() { 2 } else { 1 },
                    ngram_max: 4,
                };
                let round = if greedy {
                    spec.round(&chat.tokens, prediction_tokens, next)?
                } else {
                    let (r, committed_logits) = spec.round_with_sampler(
                        &chat.tokens,
                        prediction_tokens,
                        next,
                        |l, rec| sampler.pick(l, rec),
                    )?;
                    logits = committed_logits;
                    r
                };
                adapt.record(round.drafted, round.accepted);
                Some(round)
            } else if cfg!(target_os = "macos")
                && greedy
                && !use_pld
                && grammar.is_none()
                && super::interleave::current().is_none()
            {
                let count = greedy_window(generated.len(), remaining, t1.elapsed());
                model.try_greedy_round(next, &mut chat.session, count)?
            } else {
                None
            };
            if let Some(round) = round {
                let mut hit_stop = false;
                let mut accepted_before_stop = 0usize;
                for &emitted_tok in &round.emitted {
                    if stops.contains(&emitted_tok) {
                        finish = "stop";
                        hit_stop = true;
                        break;
                    }
                    accepted_before_stop += 1;
                    generated.push(emitted_tok);
                    let from = raw_bytes.len();
                    tok.append_token_bytes(emitted_tok, &mut raw_bytes);
                    if let Some(rules) = grammar.as_mut() {
                        rules.feed(&raw_bytes[from..]);
                    }
                    chat.tokens.push(emitted_tok);
                    if generated.len() >= max_tokens {
                        break;
                    }
                }
                if accepted_before_stop < round.emitted.len() {
                    let valid_pos = chat.tokens.len();
                    if chat.session.ssm.is_none() {
                        chat.session.truncate(valid_pos);
                    }
                }
                if let Some(stream) = stream.as_mut() {
                    emit_incremental_sse(
                        stream,
                        &raw_bytes,
                        &mut decoded_bytes,
                        &mut complete_buf,
                        &mut emitted_len,
                        parse_tools,
                        generated.len(),
                    )?;
                }
                if hit_stop || generated.len() >= max_tokens {
                    break;
                }
                greedy_next = Some(round.next);
                continue;
            }
            generated.push(next);
            let from = raw_bytes.len();
            tok.append_token_bytes(next, &mut raw_bytes);
            if let Some(rules) = grammar.as_mut() {
                rules.feed(&raw_bytes[from..]);
            }
            if let Some(stream) = stream.as_mut() {
                emit_incremental_sse(
                    stream,
                    &raw_bytes,
                    &mut decoded_bytes,
                    &mut complete_buf,
                    &mut emitted_len,
                    parse_tools,
                    generated.len(),
                )?;
            }
            // Choosing under a grammar needs the whole distribution, not
            // just its argmax.
            let wants_logits = grammar.as_ref().is_some_and(ToolGrammar::constraining);
            let batched = super::interleave::decode_step(
                model,
                next,
                &mut chat.session,
                greedy && !wants_logits,
            );
            match batched.transpose()? {
                Some(super::interleave::Next::Token(t)) => greedy_next = Some(t),
                Some(super::interleave::Next::Logits(l)) => logits = l,
                None if greedy && !wants_logits => {
                    greedy_next = Some(model.forward_greedy(next, &mut chat.session)?);
                }
                None => logits = model.forward(next, &mut chat.session)?,
            }
            chat.tokens.push(next);
        }
        Ok(())
    })?;
    let decode_secs = t1.elapsed().as_secs_f64();

    // The loopback context benchmark replays the exact templated IDs on
    // llama-server. Capture one request outside both timers. The path is
    // process-local, never read from HTTP or included in a client response.
    if let Some(path) = std::env::var_os("ALLPAKA_BENCH_SERVE_TRACE") {
        if let Ok(file) = std::fs::File::create_new(path) {
            serde_json::to_writer(
                file,
                &json!({
                    "prompt": prompt,
                    "tokens": generated,
                    "gpu": allpaka_backend::gpu::is_attached(),
                    "accelerator": {
                        "backend": if cfg!(target_os = "macos") { "metal" } else { "cuda" },
                        "device_name": allpaka_backend::gpu::device_name(),
                        "kv_format": allpaka_model::KvCache::FORMAT,
                    },
                    "greedy": greedy && !use_pld,
                }),
            )?;
        }
    }

    let text = format!("{think_prefix}{}", String::from_utf8_lossy(&raw_bytes));
    let (content, tool_calls, tool_rejections) = if parse_tools {
        parse_tool_calls_checked(&text, tool_specs)
    } else {
        (text.clone(), Vec::new(), Vec::new())
    };
    if !tool_calls.is_empty() && finish == "stop" {
        finish = "tool_calls";
    }
    println!(
        "  {} new + {common} cached prompt tok in {prefill_secs:.1}s, \
         {} generated in {decode_secs:.1}s ({:.1} tok/s)",
        prompt.len() - common,
        generated.len(),
        generated.len() as f64 / decode_secs.max(1e-9),
    );
    let new_prompt = prompt.len() - common;
    if new_prompt > 0 {
        crate::airbug::log_rate(
            "prefill",
            new_prompt,
            prefill_secs,
            new_prompt as f64 / prefill_secs.max(1e-9),
        );
    }
    if !generated.is_empty() {
        crate::airbug::log_rate(
            "decode",
            generated.len(),
            decode_secs,
            generated.len() as f64 / decode_secs.max(1e-9),
        );
    }
    resources::note_generation(
        if new_prompt > 0 {
            new_prompt as f64 / prefill_secs.max(1e-9)
        } else {
            0.0
        },
        if generated.is_empty() {
            0.0
        } else {
            generated.len() as f64 / decode_secs.max(1e-9)
        },
        chat.tokens.len(),
        chat.session.capacity(),
    );

    if streaming {
        // `complete_buf[..emitted_len]` tracks the body only; the think prefix went out first.
        // `content` is trimmed, so text streamed with leading whitespace is
        // matched without it; otherwise a refused call kept in the content
        // would never reach the client.
        let body = &content[think_prefix.len().min(content.len())..];
        let sent = &complete_buf[..emitted_len];
        let delta = unseen_content(body, sent);
        if !delta.is_empty() {
            write_sse_event(
                stream.as_mut().unwrap(),
                &json!({
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": delta}}],
                }),
            )?;
        }
        // Between the rounds of the RAG loop the caller decides whose the
        // calls are, and sends the client's with the closing events.
        if emit_done {
            write_tool_calls(stream.as_mut().unwrap(), &tool_calls)?;
        }
        if !tool_rejections.is_empty() {
            write_sse_event(
                stream.as_mut().unwrap(),
                &json!({
                    "object": "chat.completion.chunk",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "tool_call_rejections": tool_rejections,
                    }],
                }),
            )?;
        }
        if emit_done {
            write_sse_event(
                stream.as_mut().unwrap(),
                &json!({
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                    "usage": {
                        "prompt_tokens": prompt.len(),
                        "completion_tokens": generated.len(),
                        "total_tokens": prompt.len() + generated.len(),
                        "prompt_tokens_details": {"cached_tokens": common},
                    },
                    "timing": {
                        "prefill_secs": prefill_secs,
                        "decode_secs": decode_secs,
                        "tokens_per_sec": generated.len() as f64 / decode_secs.max(1e-9),
                        "cached_tokens": common,
                        "context_used": chat.tokens.len(),
                        "context_capacity": chat.session.capacity(),
                    },
                }),
            )?;
            stream.as_mut().unwrap().write_all(b"data: [DONE]\n\n")?;
        }
    }

    Ok(CompletionResult {
        content,
        tool_calls,
        tool_rejections,
        finish: finish.to_string(),
        prompt_tokens: prompt.len(),
        completion_tokens: generated.len(),
        cached_tokens: common,
        prefill_secs,
        decode_secs,
    })
}

fn write_tool_calls(stream: &mut TcpStream, calls: &[Value]) -> Result<()> {
    if calls.is_empty() {
        return Ok(());
    }
    let calls: Vec<Value> = calls
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut c = c.clone();
            c["index"] = json!(i);
            c
        })
        .collect();
    write_sse_event(
        stream,
        &json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"tool_calls": calls}}],
        }),
    )
}

pub(super) fn emit_stream_completion(
    stream: &mut TcpStream,
    completion: &CompletionResult,
    emit_content: bool,
    finish: &str,
) -> Result<()> {
    if emit_content && !completion.content.is_empty() {
        write_sse_event(
            stream,
            &json!({
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": completion.content}}],
            }),
        )?;
    }
    write_tool_calls(stream, &completion.tool_calls)?;
    write_sse_event(
        stream,
        &json!({
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": completion.prompt_tokens,
                "completion_tokens": completion.completion_tokens,
                "total_tokens": completion.prompt_tokens + completion.completion_tokens,
            },
            "timing": {
                "prefill_secs": completion.prefill_secs,
                "decode_secs": completion.decode_secs,
                "tokens_per_sec": completion.completion_tokens as f64
                    / completion.decode_secs.max(1e-9),
                "cached_tokens": completion.cached_tokens,
            },
        }),
    )?;
    stream.write_all(b"data: [DONE]\n\n")?;
    Ok(())
}

#[cfg(test)]
mod prefix_tests {
    use super::*;

    #[test]
    fn greedy_window_keeps_the_first_delta_and_limits_following_rounds() {
        use std::time::Duration;
        assert_eq!(greedy_window(0, 64, Duration::ZERO), 1);
        assert_eq!(greedy_window(1, 64, Duration::ZERO), 6);
        assert_eq!(greedy_window(4, 64, Duration::from_millis(20)), 4);
        assert_eq!(greedy_window(4, 2, Duration::from_millis(20)), 2);
        assert_eq!(greedy_window(4, 64, Duration::from_millis(66)), 1);
        assert_eq!(greedy_window(4, 0, Duration::from_millis(20)), 0);
    }

    #[test]
    #[ignore = "requires ALLPAKA_TEST_HYBRID_MODEL pointing to a hybrid GGUF"]
    fn divergent_hybrid_prompt_reuses_resident_checkpoint() -> Result<()> {
        let path = std::env::var("ALLPAKA_TEST_HYBRID_MODEL")?;
        let file = Box::leak(Box::new(allpaka_gguf::GgufFile::open(
            std::path::Path::new(&path),
        )?));
        let model = Model::load(file)?;
        let tok = Tokenizer::from_gguf(file)?;
        let template = Template::detect(&tok)?;
        let budget = memory::Budget::new(u64::MAX);
        let prefix_len: usize =
            std::env::var("ALLPAKA_TEST_PREFIX_TOKENS").map_or(Ok(128), |value| value.parse())?;
        anyhow::ensure!(
            (1..=4096).contains(&prefix_len),
            "invalid test prefix length"
        );
        let capacity = prefix_len + 32;
        let mut chat = ChatState::new(&model, &budget, capacity)?;
        assert!(chat.session.ssm.is_some());
        assert_eq!(
            memory::cache_backing_bytes(&model, chat.session.capacity()),
            chat.session.cache_backing_bytes() as u128,
        );
        // Room for the three snapshots below, whatever the model's state takes:
        // the cache silently declines an entry larger than its whole budget.
        let state = chat
            .session
            .ssm
            .as_ref()
            .map_or(0, |ssm| ssm.snapshot().len());
        let snapshot_bytes = (state + model.config.vocab as usize) * size_of::<f32>();
        let mut prefixes = PrefixCache::new(4 * snapshot_bytes);
        let registry = Arc::new(RequestRegistry::default());
        let control = registry.register(None, std::time::Duration::from_secs(300))?;
        let mut context = InferenceContext {
            model: &model,
            tok: &tok,
            template: &template,
            chat: &mut chat,
            prefixes: &mut prefixes,
            prefix_namespace: 1,
            control: &control,
            interrupt: None,
        };

        let prefix: Vec<u32> = (0..prefix_len as u32)
            .map(|i| (i * 17 + 3) % model.config.vocab)
            .collect();
        let mut old_prompt = prefix.clone();
        old_prompt.extend([4, 5, 6]);
        let mut new_prompt = prefix.clone();
        new_prompt.extend([4, 5, 7, 8]);
        prefill_prompt(&mut context, &prefix, 8, true)?;
        prefill_prompt(&mut context, &old_prompt, 8, true)?;
        let warm = prefill_prompt(&mut context, &new_prompt, 8, true)?;
        assert_eq!(warm.common, prefix.len());
        assert_eq!(context.chat.session.pos(), new_prompt.len());

        // Cached SSM state alone is insufficient for a fresh session.
        let mut fresh = ChatState::new(&model, &budget, capacity)?;
        context.chat = &mut fresh;
        let cold = prefill_prompt(&mut context, &new_prompt, 8, true)?;
        assert_eq!(cold.common, 0);
        let warm_logits = warm.cached_logits.unwrap();
        let cold_logits = cold.cached_logits.unwrap();
        assert_eq!(warm_logits.len(), cold_logits.len());
        let argmax = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(argmax(&warm_logits), argmax(&cold_logits));
        eprintln!(
            "hybrid prefill of {} tokens: warm {:.3}s, cold {:.3}s, snapshot {:.1} MiB",
            new_prompt.len(),
            warm.prefill_secs,
            cold.prefill_secs,
            snapshot_bytes as f64 / (1 << 20) as f64
        );
        Ok(())
    }
}
