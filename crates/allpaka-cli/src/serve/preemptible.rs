//! Serving a short chat request between the steps of a long one.
//!
//! Inference has one owner. Without this, a request that arrives while
//! another generates waits for all of it: on Qwen2.5-7B a chat behind an
//! 8 900-token request saw its first token after 8.8 s. Now the running
//! generation calls back after every prefill chunk and decode token; a chat
//! request waiting by then is served to completion in a session of its own,
//! and the long generation resumes. The chat waits for one step, not one
//! request. The long one is delayed by the short one, which is the point.

use super::*;

/// A waiting request is served in between only if it is this many times
/// shorter than the running one: a long request must not stall a short one
/// that happens to be running.
const SHORTER_BY: usize = 4;

/// Whether a waiting request can be served in between: a chat completion for
/// the model already running, with no named session (whose state the running
/// request may be holding), and much less work than the running request.
/// Work is prompt plus requested new tokens; the waiting prompt is estimated
/// from its body size (`context_tokens`), the running one is exact.
pub(super) fn eligible(
    requested: &str,
    serving: &str,
    connection: &QueuedConnection,
    context_tokens: usize,
    running_tokens: usize,
) -> bool {
    let chat = matches!(
        routes::classify(&connection.request_line).map(|m| m.route),
        Some(Route::ChatCompletions)
    );
    let new_tokens = connection.request["max_tokens"].as_u64().unwrap_or(256) as usize;
    let work = context_tokens.saturating_add(new_tokens);
    chat && requested == serving
        && connection.request.get("session_id").is_none()
        && work.saturating_mul(SHORTER_BY) <= running_tokens
}

/// Serve `connection` to completion on `model` in a temporary session that
/// neither reads nor fills the prefix cache, then close it.
// The engine pieces a dispatcher otherwise takes from a locked service.
#[allow(clippy::too_many_arguments)]
pub(super) fn serve(
    model_name: &str,
    connection: QueuedConnection,
    model: &Model<'static>,
    tok: &Tokenizer,
    template: &Template,
    budget: &memory::Budget,
    rag: &RagTools,
    interrupt: Option<Interrupt<'_>>,
    named: Option<(&NamedSessions, String)>,
) {
    let QueuedConnection {
        stream,
        request,
        control,
        ..
    } = connection;
    let Ok(mut error_stream) = stream.try_clone() else {
        return;
    };
    // A named session is checked out for the run and put back after, as
    // `dispatch_connection` does; otherwise a temporary one.
    let checked_out = match &named {
        Some((sessions, id)) => check_out_named(sessions, id, model, budget).map(Some),
        None => ChatState::new(model, budget, 1)
            .map(|chat| Some((chat, false)))
            .map_err(|error| (429, error.to_string())),
    };
    let (mut chat, existed) = match checked_out {
        Ok(Some(pair)) => pair,
        Ok(None) => return,
        Err((status, message)) => {
            let _ = respond(&mut error_stream, status, &json!({ "error": message }));
            router::close_politely(error_stream);
            return;
        }
    };
    let _in_use = named.as_ref().map(|(_, id)| router::InUseGuard(id.clone()));
    let mut no_prefixes = PrefixCache::new(0);
    let outcome = handle(
        stream,
        Some(Route::ChatCompletions),
        request,
        ServeRequestContext {
            model_name,
            inference: InferenceContext {
                model,
                tok,
                template,
                chat: &mut chat,
                prefixes: &mut no_prefixes,
                prefix_namespace: 0,
                control: &control,
                // Served in between, it serves no others; a worker passes the turn
                // here instead (see `interleave`).
                interrupt,
            },
            rag,
        },
    );
    let succeeded = outcome.is_ok();
    let repaired = if !succeeded {
        chat.sanitize_after_failure(model)
    } else {
        Ok(())
    };
    if let Some((sessions, id)) = named {
        check_in_named(
            sessions,
            id,
            chat,
            keep_named_session(succeeded, existed, &repaired),
        );
    }
    if let Err(error) = outcome {
        let status = if error.downcast_ref::<Interrupted>().is_some() {
            408
        } else if error.downcast_ref::<memory::Exhausted>().is_some() {
            429
        } else {
            500
        };
        let body = json!({"error": error.to_string(), "request_id": control.id});
        if control.streaming() {
            let _ = write_sse_event(&mut error_stream, &body);
            let _ = std::io::Write::write_all(&mut error_stream, b"data: [DONE]\n\n");
        } else {
            let _ = respond(&mut error_stream, status, &body);
        }
    }
    router::close_politely(error_stream);
}

fn keep_named_session(succeeded: bool, existed: bool, repaired: &Result<()>) -> bool {
    repaired.is_ok() && (succeeded || existed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_sanitization_drops_named_session_and_guard_releases_in_use_on_panic() {
        assert!(keep_named_session(true, false, &Ok(())));
        assert!(keep_named_session(false, true, &Ok(())));
        assert!(!keep_named_session(false, false, &Ok(())));
        assert!(!keep_named_session(
            false,
            true,
            &Err(anyhow::anyhow!("sanitize failed"))
        ));

        let id = "preemptible-panic-cleanup-test";
        release_named(id);
        let outcome = std::panic::catch_unwind(|| {
            session::mark_named_in_use_for_test(id);
            let _guard = router::InUseGuard(id.to_string());
            assert!(named_in_use(id));
            panic!("simulated preemptible failure");
        });
        assert!(outcome.is_err());
        assert!(!named_in_use(id));
    }
}
