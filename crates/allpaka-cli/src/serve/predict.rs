//! Prompt-lookup draft configuration, ghost-text continuation, and follow-up suggestions.

use super::messages::content_parts;
use allpaka_model::Tokenizer;
use serde_json::Value;
use std::cell::RefCell;
use std::collections::VecDeque;

/// Most tokens the per-thread message encoding memo holds. The predict endpoint is
/// called as the user types, so the same conversation is re-tokenized dozens of
/// times a second; the memo only has to survive one editing burst.
const MESSAGE_MEMO_TOKENS: usize = 262_144;

thread_local! {
    /// `(message text, its tokens)`, most recently used first, tagged with the
    /// tokenizer that produced them.
    static MESSAGE_MEMO: RefCell<VecDeque<MemoEntry>> = const { RefCell::new(VecDeque::new()) };
}

struct MemoEntry {
    /// Address of the `Tokenizer` that encoded this text. Serving models are leaked
    /// for the life of the process (`serve::load_model_service`), so an address
    /// identifies one tokenizer forever.
    owner: usize,
    text: String,
    ids: Vec<u32>,
}

/// Encode every message of the conversation into `pool`, taking unchanged messages
/// from the memo. Only the text that differs between two keystrokes is tokenized.
fn encode_messages(tok: &Tokenizer, owner: usize, raw: &[Value], pool: &mut Vec<u32>) {
    MESSAGE_MEMO.with(|memo| {
        let mut memo = memo.borrow_mut();
        for message in raw {
            let content = &message["content"];
            let text = match content.as_str() {
                Some(text) => std::borrow::Cow::Borrowed(text),
                None => std::borrow::Cow::Owned(content_parts(content).0),
            };
            if text.is_empty() {
                continue;
            }
            // History arrives oldest first. On a repeated conversation the next
            // hit is usually at the back, so neither end needs to shift entries.
            let entry = if let Some(at) = memo
                .iter()
                .rposition(|entry| entry.owner == owner && entry.text == text)
            {
                memo.remove(at).expect("index from memo")
            } else {
                // Failed encodings cost zero tokens and evade the memo limit.
                let Ok(ids) = tok.encode(&text) else {
                    continue;
                };
                MemoEntry {
                    owner,
                    text: text.into_owned(),
                    ids,
                }
            };
            pool.extend_from_slice(&entry.ids);
            memo.push_front(entry);
        }
        let mut kept = 0usize;
        memo.retain(|entry| {
            kept += entry.ids.len();
            kept <= MESSAGE_MEMO_TOKENS
        });
    });
}

/// Extract predicted text from an OpenAI `prediction` parameter:
/// supports `"string"`, `{"type": "content", "content": "string"}`, or
/// `{"type": "content", "content": [{"type": "text", "text": "..."}]}`.
pub(crate) fn extract_prediction_text(prediction: &Value) -> String {
    if let Some(s) = prediction.as_str() {
        return s.to_string();
    }
    if prediction.is_object() {
        return content_parts(&prediction["content"]).0;
    }
    String::new()
}

/// Resolve the number of prompt-lookup draft tokens per round (`0` disables PLD).
pub(crate) fn parse_prompt_lookup_k(val: &Value, default_enabled: bool) -> usize {
    if let Some(b) = val.as_bool() {
        return if b { 4 } else { 0 };
    }
    if let Some(n) = val.as_u64() {
        return (n as usize).min(16);
    }
    if default_enabled {
        4
    } else {
        0
    }
}

/// Map a match end in the lowercased string back to the original text.
/// A match ending inside a multi-character expansion has no source boundary.
fn original_end(text: &str, lower_end: usize) -> Option<usize> {
    if text.is_ascii() {
        return Some(lower_end);
    }
    let mut offset = 0;
    for (start, ch) in text.char_indices() {
        offset += ch.to_lowercase().map(char::len_utf8).sum::<usize>();
        if offset >= lower_end {
            return (offset == lower_end).then_some(start + ch.len_utf8());
        }
    }
    None
}

/// Predict inline ghost-text continuation for `draft` using conversation token
/// N-grams and message text prefixes.
pub(crate) fn predict_prompt_continuation(
    tok: &Tokenizer,
    raw_messages: &[Value],
    context_tokens: &[u32],
    draft: &str,
    max_k: usize,
) -> String {
    if draft.is_empty() || max_k == 0 {
        return String::new();
    }

    // 1. Token-level N-gram lookup against context_tokens + encoded messages.
    if let Ok(draft_tokens) = tok.encode(draft) {
        if let Some(&last_tok) = draft_tokens.last() {
            let prefix_history = &draft_tokens[..draft_tokens.len() - 1];
            let mut pool = Vec::with_capacity(context_tokens.len() + draft_tokens.len() + 256);
            pool.extend_from_slice(context_tokens);
            encode_messages(
                tok,
                std::ptr::from_ref(tok) as usize,
                raw_messages,
                &mut pool,
            );
            // Append prefix_history at the tail of `pool` so `find_prompt_drafts`
            // sees the draft's own preceding tokens as the suffix context.
            let search_len = pool.len();
            pool.extend_from_slice(prefix_history);
            let min_n = if prefix_history.is_empty() { 1 } else { 2 };
            let drafts = allpaka_model::speculate::find_prompt_drafts(
                &pool,
                &pool[..search_len],
                last_tok,
                max_k,
                min_n,
                4,
            );
            if !drafts.is_empty() {
                let decoded = tok.decode(&drafts);
                let clean = decoded
                    .lines()
                    .next()
                    .unwrap_or("")
                    .trim_end_matches('\u{FFFD}');
                if !clean.is_empty() {
                    return clean.to_string();
                }
            }
        }
    }

    // 2. Fallback: case-insensitive substring/word-prefix continuation from raw messages.
    let draft_lower = draft.to_lowercase();
    let tail = draft_lower
        .split_whitespace()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join(" ");
    if tail.len() >= 3 {
        for m in raw_messages.iter().rev() {
            let text = content_parts(&m["content"]).0;
            let text_lower = text.to_lowercase();
            if let Some(pos) = text_lower.rfind(&tail) {
                if let Some(after_byte) = original_end(&text, pos + tail.len()) {
                    let rest = &text[after_byte..];
                    let line = rest.lines().next().unwrap_or("");
                    let words: Vec<&str> =
                        line.split_inclusive(char::is_whitespace).take(6).collect();
                    let cont = words.concat();
                    if !cont.trim().is_empty() {
                        return cont;
                    }
                }
            }
        }
    }

    String::new()
}

/// Generate context-aware follow-up prompt suggestions for the chat UI.
pub(crate) fn predict_followup_prompts(raw_messages: &[Value]) -> Vec<String> {
    let Some(last) = raw_messages.last() else {
        return vec![
            "Объясни архитектуру этого проекта".into(),
            "Напиши быстрый код на Rust с тестами".into(),
            "Найди узкие места и точки оптимизации".into(),
        ];
    };
    let text = content_parts(&last["content"]).0;
    let lower = text.to_lowercase();
    let mut out = Vec::with_capacity(4);
    if text.contains("```") || lower.contains("fn ") || lower.contains("impl ") {
        out.push("Напиши модульные тесты для этого кода".into());
        out.push("Оптимизируй производительность и убери лишние аллокации".into());
        out.push("Разбери возможные граничные случаи и ошибки".into());
    } else if lower.contains("ошибк") || lower.contains("error") || lower.contains("bug") {
        out.push("Предложи минимальный фикс и проверь тестами".into());
        out.push("Почему возникла эта проблема?".into());
        out.push("Как предотвратить подобные ошибки в будущем?".into());
    } else {
        out.push("Приведи конкретный пример кода".into());
        out.push("Расскажи подробнее про внутреннее устройство".into());
        out.push("Сравни плюсы и минусы этого подхода".into());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_prediction_supports_string_and_openai_object() {
        assert_eq!(extract_prediction_text(&json!("fast draft")), "fast draft");
        assert_eq!(
            extract_prediction_text(&json!({
                "type": "content",
                "content": "predicted output"
            })),
            "predicted output"
        );
        assert_eq!(
            extract_prediction_text(&json!({
                "type": "content",
                "content": [{"type": "text", "text": "part1 "}, {"type": "text", "text": "part2"}]
            })),
            "part1 part2"
        );
        assert_eq!(extract_prediction_text(&json!(null)), "");
    }

    #[test]
    fn prompt_lookup_k_parses_bool_int_and_defaults() {
        assert_eq!(parse_prompt_lookup_k(&json!(null), true), 4);
        assert_eq!(parse_prompt_lookup_k(&json!(null), false), 0);
        assert_eq!(parse_prompt_lookup_k(&json!(false), true), 0);
        assert_eq!(parse_prompt_lookup_k(&json!(true), false), 4);
        assert_eq!(parse_prompt_lookup_k(&json!(8), false), 8);
        assert_eq!(parse_prompt_lookup_k(&json!(100), true), 16);
    }

    #[test]
    fn followup_suggestions_adapt_to_conversation_context() {
        let initial = predict_followup_prompts(&[]);
        assert_eq!(initial.len(), 3);
        let code_turn = vec![json!({"role": "assistant", "content": "```rust\nfn main() {}\n```"})];
        let after_code = predict_followup_prompts(&code_turn);
        assert!(after_code[0].contains("тесты"));
    }
}
#[cfg(test)]
mod memo_tests {
    use super::encode_messages;
    use allpaka_model::Tokenizer;
    use serde_json::json;

    fn tokenizer() -> Tokenizer {
        let pieces = Tokenizer::byte_level_pieces();
        Tokenizer::for_testing(&pieces, &[]).expect("byte-level tokenizer")
    }

    fn texts() -> Vec<String> {
        vec![
            "the quick brown fox".to_string(),
            "writes code and reads files".to_string(),
            "".to_string(),
        ]
    }

    #[test]
    fn regression_failed_encodings_do_not_fill_the_memo() {
        let tok = Tokenizer::for_testing(&["a".to_owned()], &[]).unwrap();
        let owner = std::ptr::from_ref(&tok) as usize;
        let mut pool = Vec::new();
        let messages = [json!({"content": "b"}), json!({"content": "a"})];
        encode_messages(&tok, owner, &messages, &mut pool);
        assert_eq!(pool, [0]);
        super::MESSAGE_MEMO.with(|memo| {
            assert!(memo.borrow().iter().all(|entry| !entry.ids.is_empty()));
        });
    }

    #[test]
    fn memoized_encoding_equals_a_fresh_one() {
        let tok = tokenizer();
        let owner = std::ptr::from_ref(&tok) as usize;
        let messages: Vec<serde_json::Value> =
            texts().iter().map(|t| json!({"content": t})).collect();
        let mut fresh: Vec<u32> = Vec::new();
        for text in texts().iter().filter(|t| !t.is_empty()) {
            fresh.extend(tok.encode(text).unwrap());
        }
        let mut first = Vec::new();
        encode_messages(&tok, owner, &messages, &mut first);
        assert_eq!(first, fresh, "the memo changed the pool");
        // Again through the memoized path, and again after an edit that leaves one
        // message unchanged: results must not depend on which order things were
        // encoded in.
        let mut second = Vec::new();
        encode_messages(&tok, owner, &messages, &mut second);
        assert_eq!(second, fresh, "a memo hit answered differently");
        let edited = vec![
            json!({"content": "the quick brown cat"}),
            messages[1].clone(),
            messages[2].clone(),
        ];
        let mut third = Vec::new();
        encode_messages(&tok, owner, &edited, &mut third);
        let mut expected = Vec::new();
        expected.extend(tok.encode("the quick brown cat").unwrap());
        expected.extend(tok.encode(texts()[1].as_str()).unwrap());
        assert_eq!(third, expected, "an edited message reused a stale entry");
    }

    #[test]
    fn fallback_keeps_original_offsets_after_unicode_case_changes() {
        // Incomplete vocabulary forces the text fallback.
        let tok = Tokenizer::for_testing(&["a".to_owned()], &[]).unwrap();
        for prefix in ["İ", "K", "İK"] {
            let messages = [json!({"content": format!("{prefix} TESTword")})];
            assert_eq!(
                super::predict_prompt_continuation(&tok, &messages, &[], "test", 8),
                "word",
                "{prefix}"
            );
        }
    }

    #[test]
    fn memo_preserves_duplicates_and_multipart_edits() {
        let tok = tokenizer();
        let owner = std::ptr::from_ref(&tok) as usize;
        for last in ["one", "two", "one"] {
            let messages = [
                json!({"content":"one"}),
                json!({"content":[{"type":"text","text":"t"},{"type":"input_text","text":"wo"}]}),
                json!({"content":last}),
            ];
            let mut pool = vec![42];
            encode_messages(&tok, owner, &messages, &mut pool);
            let mut expected = vec![42];
            for text in ["one", "two", last] {
                expected.extend(tok.encode(text).unwrap());
            }
            assert_eq!(pool, expected);
        }
    }

    #[test]
    fn memo_never_crosses_tokenizers() {
        let first = tokenizer();
        let mut pieces = Tokenizer::byte_level_pieces();
        pieces.reverse();
        let second = Tokenizer::for_testing(&pieces, &[]).unwrap();
        let text = "shared message text";
        let messages = vec![json!({"content": text})];
        let mut a = Vec::new();
        encode_messages(
            &first,
            std::ptr::from_ref(&first) as usize,
            &messages,
            &mut a,
        );
        let mut b = Vec::new();
        encode_messages(
            &second,
            std::ptr::from_ref(&second) as usize,
            &messages,
            &mut b,
        );
        assert_ne!(a, b);
        assert_eq!(a, first.encode(text).unwrap());
        assert_eq!(b, second.encode(text).unwrap());
    }
    #[test]
    #[ignore = "CPU A/B for the prompt-predict pool build"]
    fn pool_memo_stage() {
        use std::time::Instant;
        let tok = tokenizer();
        let owner = std::ptr::from_ref(&tok) as usize;
        let words = [
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "writes", "code",
        ];
        let messages: Vec<serde_json::Value> = (0..60)
            .map(|i| {
                let mut text = String::new();
                for w in 0..150 {
                    text.push_str(words[(i + w) % words.len()]);
                    text.push(' ');
                }
                json!({ "content": text })
            })
            .collect();
        let bytes: usize = messages
            .iter()
            .map(|m| m["content"].as_str().unwrap_or_default().len())
            .sum();
        let mut cold = f64::MAX;
        let mut warm = f64::MAX;
        for round in 0..6 {
            if round == 0 {
                // Cold: nothing memoized yet, the shape of the first call.
                let mut pool = Vec::new();
                let t = Instant::now();
                encode_messages(&tok, owner, &messages, &mut pool);
                cold = cold.min(t.elapsed().as_secs_f64());
                std::hint::black_box(pool);
                continue;
            }
            let t = Instant::now();
            let mut pool = Vec::new();
            encode_messages(&tok, owner, &messages, &mut pool);
            warm = warm.min(t.elapsed().as_secs_f64());
            std::hint::black_box(pool);
        }
        // The pre-memo behaviour, for the ratio the endpoint actually used to pay.
        let mut plain = f64::MAX;
        for _ in 0..6 {
            let t = Instant::now();
            let mut pool = Vec::new();
            for message in &messages {
                let text = message["content"].as_str().unwrap_or_default();
                if !text.is_empty() {
                    pool.extend(tok.encode(text).unwrap());
                }
            }
            plain = plain.min(t.elapsed().as_secs_f64());
            std::hint::black_box(pool);
        }
        println!(
            "conversation {} KiB: rebuilding every call {:.2} ms, memoized cold {:.2} ms, warm {:.3} ms ({:.0}x over the old path)",
            bytes / 1024,
            plain * 1e3,
            cold * 1e3,
            warm * 1e3,
            plain / warm.max(f64::MIN_POSITIVE)
        );
    }

    #[test]
    #[ignore = "release benchmark of repeated distinct messages"]
    fn repeated_pool() {
        let tok = tokenizer();
        let owner = std::ptr::from_ref(&tok) as usize;
        for n in [10, 60, 240] {
            let msgs: Vec<_> = (0..n)
                .map(|i| json!({"content": format!("turn {i} {}", "some text ".repeat(80))}))
                .collect();
            let mut pool = Vec::new();
            encode_messages(&tok, owner, &msgs, &mut pool);
            let want = pool.clone();
            let mut samples = vec![];
            for _ in 0..101 {
                let start = std::time::Instant::now();
                for _ in 0..10 {
                    pool.clear();
                    encode_messages(&tok, owner, std::hint::black_box(&msgs), &mut pool);
                    std::hint::black_box(&pool);
                }
                samples.push(start.elapsed().as_nanos() / 10);
                assert_eq!(pool, want);
            }
            samples.sort_unstable();
            println!(
                "n={n} p25/50/75 ns {} {} {}",
                samples[25], samples[50], samples[75]
            );
        }
    }
}
