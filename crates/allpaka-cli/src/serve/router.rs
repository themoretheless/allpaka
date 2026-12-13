//! Connection routing: read and classify a request, resolve the model it
//! names, and dispatch it to the matching endpoint handler.

use super::*;

/// Answers every request that does not need a loaded model. Which routes are in
/// this set is a contract, not a cache: `/health` and `/resources` are the only
/// probes that answer while the model lock is held, and `watch::classify` uses
/// exactly that asymmetry to tell an outage from a busy engine. Moving a
/// post-lock route up here would make every probe answer pre-lock and turn
/// "held by the generation" into a silent "Ready".
pub(super) fn prepare_connection(
    mut stream: TcpStream,
    default_model: &str,
    max_context_tokens: usize,
    registry: &Arc<RequestRegistry>,
) -> Result<Option<(String, usize, QueuedConnection)>> {
    let request = http::read_request_full(&mut stream)?;
    if let Err((status, message)) = access::policy().check(&request) {
        respond(&mut stream, status, &json!({ "error": message }))?;
        return Ok(None);
    }
    let http::Request {
        line: request_line,
        body,
        ..
    } = request;
    match routes::classify(&request_line) {
        Some(Matched {
            route: Route::Health,
            ..
        }) => {
            respond(&mut stream, 200, &json!({"status":"ok"}))?;
            return Ok(None);
        }
        Some(Matched {
            route: Route::Resources,
            ..
        }) => {
            respond(&mut stream, 200, &resources::snapshot())?;
            return Ok(None);
        }
        Some(Matched {
            route: Route::CancelRequest,
            param: id,
        }) => {
            cancel_request(&mut stream, registry, id)?;
            return Ok(None);
        }
        _ => {}
    }
    let body_len = body.len();
    let request: Value = if body.is_empty() {
        json!({})
    } else {
        serde_json::from_str(&body)?
    };
    if let Some(id) = request.get("session_id") {
        anyhow::ensure!(
            id.as_str()
                .is_some_and(|id| !id.is_empty() && id.len() <= 128),
            "invalid session_id"
        );
    }
    if let Some(id) = request.get("request_id") {
        anyhow::ensure!(id.is_string(), "request_id must be a string");
    }
    if let Some(tokens) = request.get("max_tokens") {
        anyhow::ensure!(
            tokens
                .as_u64()
                .is_some_and(|n| n > 0 && n <= MAX_NEW_TOKENS as u64),
            "max_tokens must be in 1..={MAX_NEW_TOKENS}"
        );
    }
    let timeout_ms = match request.get("timeout_ms") {
        None => 120_000,
        Some(value) => value
            .as_u64()
            .filter(|n| (1..=600_000).contains(n))
            .context("timeout_ms must be in 1..=600000")?,
    };
    let control = registry.register(
        request["request_id"].as_str(),
        std::time::Duration::from_millis(timeout_ms),
    )?;
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(timeout_ms)));
    let _ = stream.set_write_timeout(Some(std::time::Duration::from_millis(
        timeout_ms.max(30_000),
    )));
    let requested = request["model"]
        .as_str()
        .map(ToOwned::to_owned)
        .filter(|model| model != "allpaka")
        .unwrap_or_else(|| default_model.to_string());
    let context_tokens = body_len.div_ceil(4).clamp(1, max_context_tokens.max(1));
    Ok(Some((
        requested,
        context_tokens,
        QueuedConnection {
            stream,
            request_line,
            request,
            control,
        },
    )))
}

/// End a connection so the client sees the end of the reply, not a reset.
///
/// A streamed reply has no length: the client reads until the connection
/// ends. Dropping the socket straight after the last write ended about 4% of
/// streamed replies on Windows with a connection reset instead (13 of 300 on
/// the loopback fixture; 0 of 300 with this). So: say we are done writing,
/// then wait briefly for the client to close its side, discarding anything it
/// still sends.
pub(super) fn close_politely(mut stream: TcpStream) {
    use std::io::Read;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(50)));
    let mut sink = [0u8; 1024];
    // Bounded: a peer that keeps sending is not waited on.
    for _ in 0..16 {
        match stream.read(&mut sink) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
    }
}

pub(super) fn resolve_model_name(requested: &str, available: &[String]) -> Option<String> {
    if available.iter().any(|name| name == requested) {
        return Some(requested.to_owned());
    }
    let mut matches = available
        .iter()
        .filter(|name| name.starts_with(requested))
        .cloned();
    let candidate = matches.next()?;
    matches.next().is_none().then_some(candidate)
}

pub(super) fn dispatch_connection(
    model_name: String,
    connection: QueuedConnection,
    runtime: &mut ServerRuntime,
    rag: &RagTools,
    interrupt: Option<Interrupt<'_>>,
) -> Result<()> {
    let route = routes::classify(&connection.request_line).map(|matched| matched.route);
    if route.is_none() {
        let allow = routes::allowed(&connection.request_line);
        if !allow.is_empty() {
            let mut stream = connection.stream;
            return respond_with_headers(
                &mut stream,
                405,
                &[("Allow", &allow.join(", "))],
                &json!({"error": "method not allowed", "allow": allow}),
            );
        }
    }
    match route {
        Some(Route::Catalog) => return catalog(&connection.stream),
        Some(Route::Launch) => return relaunch(connection),
        Some(Route::Models) => return list_models(&connection.stream, runtime),
        _ => {}
    }
    let available_models = runtime.model_names();
    let Some(model_name) = resolve_model_name(&model_name, &available_models) else {
        let mut stream = connection.stream;
        return respond(
            &mut stream,
            404,
            &json!({"error": format!("unknown model: {model_name}")}),
        );
    };
    let Some(slot) = runtime.model(&model_name) else {
        anyhow::bail!("resolved model disappeared from registry: {model_name}");
    };
    let mut service = match slot.lock() {
        Ok(service) => service,
        Err(poisoned) => {
            // A previous request panicked mid-generation: the default chat
            // may hold half-written KV, so reset it before serving again.
            let mut service = poisoned.into_inner();
            let ModelService { model, chat, .. } = &mut *service;
            chat.sanitize_after_failure(model)?;
            slot.clear_poison();
            service
        }
    };
    let is_chat = matches!(route, Some(Route::ChatCompletions | Route::PromptPrewarm));
    let session_id = match connection.request.get("session_id") {
        None => None,
        Some(value) => match value
            .as_str()
            .filter(|id| !id.is_empty() && id.len() <= 128)
        {
            Some(id) => Some(id.to_owned()),
            None => {
                let mut stream = connection.stream;
                return respond(
                    &mut stream,
                    400,
                    &json!({"error": "session_id must be a non-empty string of at most 128 bytes"}),
                );
            }
        },
    };
    // Fallible setup happens before a named session is checked out, so an
    // early return here cannot leave the session marked in use.
    let mut template = Template::detect(&service.tokenizer)?;
    if let Template::ChatMl {
        force_think: enabled,
        ..
    } = &mut template
    {
        *enabled = service.force_think;
    }
    let mut error_stream = connection.stream.try_clone()?;
    let ModelService {
        model,
        tokenizer,
        force_think: _,
        chat: default_chat,
        sessions,
    } = &mut *service;

    // Checkout a named session if `session_id` was provided on a chat/prewarm
    // route; otherwise reuse `default_chat` across non-sessioned turns without
    // destroying its KV cache or allocating dummy 1-token sessions.
    let mut checked_out_session: Option<(String, ChatState, bool)> = None;
    // Releases the in-use mark if this thread unwinds before check-in.
    let mut _in_use: Option<InUseGuard> = None;
    if is_chat {
        if let Some(id) = session_id {
            // A worker generation (`interleave`) may still be running this
            // session: wait for it, as a request queued behind it would,
            // passing it the turn this thread holds meanwhile.
            while named_in_use(&id) && connection.control.check().is_ok() {
                match super::interleave::current() {
                    Some(gate) => gate.pass(),
                    None => std::thread::sleep(std::time::Duration::from_millis(5)),
                }
            }
            match check_out_named(sessions, &id, model, &default_chat.memory.budget()) {
                Ok((session_chat, existed)) => {
                    _in_use = Some(InUseGuard(id.clone()));
                    checked_out_session = Some((id, session_chat, existed));
                }
                Err((status, message)) => {
                    let mut stream = connection.stream;
                    return respond(&mut stream, status, &json!({ "error": message }));
                }
            }
        }
    }

    let active_chat: &mut ChatState = match checked_out_session.as_mut() {
        Some((_, session_chat, _)) => session_chat,
        None => default_chat,
    };

    let prefix_namespace = model_prefix_namespace(&model_name);
    let prefixes = runtime.prefixes();
    let outcome = handle(
        connection.stream,
        route,
        connection.request,
        ServeRequestContext {
            model_name: &model_name,
            inference: InferenceContext {
                model,
                tok: tokenizer,
                template: &template,
                chat: active_chat,
                prefixes,
                prefix_namespace,
                control: &connection.control,
                interrupt,
            },
            rag,
        },
    );
    let succeeded = outcome.is_ok();
    if let Err(error) = outcome {
        let status = if error.downcast_ref::<Interrupted>().is_some() {
            408
        } else if error.downcast_ref::<memory::Exhausted>().is_some() {
            429
        } else {
            500
        };
        let body = json!({"error":error.to_string(), "request_id":connection.control.id});
        // Best effort: the client may already be gone, and that must not
        // skip the state repair below.
        let written = if connection.control.streaming() {
            write_sse_event(&mut error_stream, &body)
                .and_then(|()| Ok(error_stream.write_all(b"data: [DONE]\n\n")?))
        } else {
            respond(&mut error_stream, status, &body)
        };
        if let Err(write_error) = written {
            println!(
                "request {}: error reply not delivered: {write_error:#}",
                connection.control.id
            );
        }
    }
    close_politely(error_stream);
    let mut repaired = Ok(());
    if is_chat {
        if !succeeded {
            repaired = active_chat.sanitize_after_failure(model);
        }
        if let Some((id, session_chat, had_existing_session)) = checked_out_session {
            check_in_named(
                sessions,
                id,
                session_chat,
                repaired.is_ok() && (succeeded || had_existing_session),
            );
        }
    }
    repaired
}

/// Drops the in-use mark of a named session on unwind; a normal check-in
/// releases it first, which makes this a no-op.
pub(super) struct InUseGuard(pub(super) String);

impl Drop for InUseGuard {
    fn drop(&mut self) {
        release_named(&self.0);
    }
}

/// `POST /v1/requests/{id}/cancel`: 200 when a live request was cancelled,
/// 404 when no request has that id.
fn cancel_request(stream: &mut TcpStream, registry: &RequestRegistry, id: &str) -> Result<()> {
    let cancelled = registry.cancel(id);
    respond(
        stream,
        if cancelled { 200 } else { 404 },
        &json!({"cancelled":cancelled}),
    )
}

/// `GET /v1/catalog`: GGUF files found on disk that `/v1/launch` can start.
fn catalog(stream: &TcpStream) -> Result<()> {
    respond(
        &mut stream.try_clone()?,
        200,
        &json!({"object": "list", "data": launch::list_models()}),
    )
}

/// `POST /v1/launch`: schedule a restart on another model and exit, or 400
/// when the path cannot be launched.
fn relaunch(connection: QueuedConnection) -> Result<()> {
    let path = connection.request["path"].as_str().unwrap_or("");
    let mut stream = connection.stream;
    match launch::schedule_known(path) {
        Ok(()) => {
            respond(&mut stream, 200, &json!({"status": "restarting"}))?;
            let _ = stream.flush();
            println!("relaunch: {path}");
            std::process::exit(0);
        }
        Err(error) => respond(&mut stream, 400, &json!({"error": error.to_string()})),
    }
}

/// `GET /v1/models`: the resident models, OpenAI list shape.
fn list_models(stream: &TcpStream, runtime: &ServerRuntime) -> Result<()> {
    let data = runtime
        .model_names()
        .into_iter()
        .map(|id| {
            let mut model = json!({"id": id, "object": "model", "owned_by": "allpaka"});
            if let Some(key) = runtime.file_key(&id) {
                model["allpaka_file_key"] = json!(key);
            }
            model
        })
        .collect::<Vec<_>>();
    respond(
        &mut stream.try_clone()?,
        200,
        &json!({"object": "list", "data": data}),
    )
}

#[cfg(test)]
mod model_resolution_tests {
    use super::resolve_model_name;

    #[test]
    fn aliases_must_be_unique_and_exact_names_win() {
        let names = vec!["qwen3".into(), "qwen3-0.6b".into(), "llama-3".into()];

        assert_eq!(
            resolve_model_name("qwen3", &names).as_deref(),
            Some("qwen3")
        );
        assert_eq!(
            resolve_model_name("qwen3-0", &names).as_deref(),
            Some("qwen3-0.6b")
        );
        assert_eq!(resolve_model_name("qwen", &names), None);
        assert_eq!(resolve_model_name("mistral", &names), None);
    }
}
