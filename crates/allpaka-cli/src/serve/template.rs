//! Chat template detection, prompt formatting, and stop token sets.

use allpaka_model::Tokenizer;
use anyhow::{bail, Context, Result};

/// Use known text formats and explicit delimiters. Some families share a
/// vocabulary, so also check the GGUF template before using a generic fallback.
pub(crate) enum Template {
    Gemma {
        bos: u32,
        start: u32,
        end: u32,
    },
    Mistral {
        bos: u32,
        start: u32,
        end: u32,
        eos: u32,
    },
    Zephyr {
        bos: u32,
        eos: u32,
    },
    Yi {
        end: u32,
    },
    DeepSeek {
        bos: u32,
        user: u32,
        assistant: u32,
        eos: u32,
    },
    /// `<|im_start|>role\n...<|im_end|>\n` - Qwen and much of the ecosystem.
    /// `force_think` mirrors the GGUF chat template of the thinking Qwen
    /// generations: the assistant turn is primed with a literal `<think>\n`
    /// (llama.cpp renders the same prefix from the jinja template).
    ChatMl {
        im_start: u32,
        im_end: u32,
        think: Option<u32>,
        force_think: bool,
        /// The opening marker, for a file whose tokenizer puts one in front
        /// of every prompt (`add_bos_token`); the template text names none.
        bos: Option<u32>,
        /// What the system turn says when the client sent no system message;
        /// `None` leaves the turn out. Qwen2.5 and SmolLM2 introduce
        /// themselves, Nemotron 3 writes the turn empty.
        default_system: Option<String>,
        /// Nemotron 3 again: `<think>` and `</think>`, written as an empty
        /// block in front of every past answer, whose own reasoning is
        /// dropped.
        closed_think: Option<(u32, u32)>,
    },
    /// `<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>` - Llama 3.
    Llama3 {
        bos: u32,
        start_header: u32,
        end_header: u32,
        eot: u32,
    },
    /// `[gMASK]<sop><|user|>\n...<|assistant|>\n` - GLM-4.x (ChatGLM).
    Glm {
        gmask: Option<u32>,
        sop: Option<u32>,
        system: u32,
        user: u32,
        assistant: u32,
    },
    /// Nemotron Nano v2, the Mamba2 hybrid:
    /// `<SPECIAL_10>System\n...\n\n<SPECIAL_11>User\n...\n<SPECIAL_11>Assistant\n...\n<SPECIAL_12>\n`.
    /// The assistant turn is primed with `<think>\n`, the template's
    /// default; its `/think` and `/no_think` switches inside a message are
    /// not interpreted. Nemotron 3 speaks ChatML instead.
    Nemotron {
        bos: Option<u32>,
        system: u32,
        turn: u32,
        end: u32,
        think: Option<u32>,
    },
}

impl Template {
    pub(crate) fn detect(tok: &Tokenizer) -> Result<Self> {
        let source = tok.chat_template().unwrap_or_default();
        if let (Some(bos), Some(user), Some(assistant), Some(eos)) = (
            tok.piece_id("<｜begin▁of▁sentence｜>"),
            tok.piece_id("<｜User｜>"),
            tok.piece_id("<｜Assistant｜>"),
            tok.piece_id("<｜end▁of▁sentence｜>"),
        ) {
            return Ok(Self::DeepSeek {
                bos,
                user,
                assistant,
                eos,
            });
        }
        if let (Some(start), Some(end)) = (
            tok.piece_id("<start_of_turn>"),
            tok.piece_id("<end_of_turn>"),
        ) {
            return Ok(Self::Gemma {
                bos: tok.bos.context("Gemma needs BOS")?,
                start,
                end,
            });
        }
        // The marker tokens are unused slots of a Mistral-family vocabulary,
        // so the template text has to say they carry the turns.
        if source.contains("<SPECIAL_11>User") {
            if let (Some(system), Some(turn), Some(end)) = (
                tok.piece_id("<SPECIAL_10>"),
                tok.piece_id("<SPECIAL_11>"),
                tok.piece_id("<SPECIAL_12>"),
            ) {
                return Ok(Self::Nemotron {
                    bos: tok.bos,
                    system,
                    turn,
                    end,
                    think: tok.piece_id("<think>"),
                });
            }
        }
        if source.contains("[INST]") && source.contains("[/INST]") {
            return Ok(Self::Mistral {
                bos: tok.bos.context("Mistral needs BOS")?,
                start: tok.piece_id("[INST]").context("missing [INST] token")?,
                end: tok.piece_id("[/INST]").context("missing [/INST] token")?,
                eos: tok.eos.context("Mistral needs EOS")?,
            });
        }
        if source.contains("<|user|>")
            && source.contains("<|assistant|>")
            && source.contains("eos_token")
            && tok.piece_id("<|user|>").is_none()
        {
            return Ok(Self::Zephyr {
                bos: tok.bos.context("Zephyr needs BOS")?,
                eos: tok.eos.context("Zephyr needs EOS")?,
            });
        }
        if let (Some(im_start), Some(im_end)) =
            (tok.piece_id("<|im_start|>"), tok.piece_id("<|im_end|>"))
        {
            // Yi writes the system text bare and has no system turn at all;
            // Nemotron 3 shares the other two markers and is ChatML proper.
            let system_turn = source.contains("<|im_start|>system");
            if source.contains("system_message is defined")
                && source.contains("<|im_start|>user")
                && !system_turn
            {
                return Ok(Self::Yi { end: im_end });
            }
            // Nemotron 3 defaults the system text to "" and renders the turn
            // whenever that text is defined, which is always.
            let nemotron3 = system_turn
                && source.contains("system_message is defined")
                && source.contains("set system_message = \"\"");
            let think = tok.piece_id("<think>");
            return Ok(Template::ChatMl {
                im_start,
                im_end,
                think,
                force_think: false,
                bos: tok.bos.filter(|_| tok.add_bos),
                default_system: if nemotron3 {
                    Some(String::new())
                } else {
                    fixed_system_text(source)
                },
                closed_think: think
                    .zip(tok.piece_id("</think>"))
                    .filter(|_| nemotron3 && source.contains("<think></think>")),
            });
        }
        if let (Some(start_header), Some(end_header), Some(eot)) = (
            tok.piece_id("<|start_header_id|>"),
            tok.piece_id("<|end_header_id|>"),
            tok.piece_id("<|eot_id|>"),
        ) {
            return Ok(Template::Llama3 {
                bos: tok.bos.context("llama3 template needs a BOS token")?,
                start_header,
                end_header,
                eot,
            });
        }
        if let (Some(system), Some(user), Some(assistant)) = (
            tok.piece_id("<|system|>"),
            tok.piece_id("<|user|>"),
            tok.piece_id("<|assistant|>"),
        ) {
            return Ok(Template::Glm {
                gmask: tok.piece_id("[gMASK]"),
                sop: tok.piece_id("<sop>"),
                system,
                user,
                assistant,
            });
        }
        bail!("unsupported chat template or missing chat delimiters");
    }

    /// See `default_system` of [`Template::ChatMl`].
    pub(crate) fn default_system(&self) -> Option<&str> {
        match self {
            Self::ChatMl { default_system, .. } => default_system.as_deref(),
            _ => None,
        }
    }

    pub(crate) fn name(&self) -> &'static str {
        match self {
            Self::ChatMl { .. } => "chatml",
            Self::Llama3 { .. } => "llama3",
            Self::Glm { .. } => "glm",
            Self::Gemma { .. } => "gemma",
            Self::Mistral { .. } => "mistral",
            Self::Zephyr { .. } => "zephyr",
            Self::Yi { .. } => "yi",
            Self::DeepSeek { .. } => "deepseek",
            Self::Nemotron { .. } => "nemotron",
        }
    }

    /// The literal prefix the assistant turn was primed with (`<think>\n`
    /// for the thinking Qwens, empty otherwise). The reply text gets it back
    /// so clients see the complete `<think>...</think>` block.
    pub(crate) fn think_prefix(&self) -> &'static str {
        match self {
            Template::ChatMl {
                force_think: true, ..
            }
            | Template::Nemotron { .. } => "<think>\n",
            _ => "",
        }
    }

    /// Format a conversation into token ids, ending where the assistant
    /// starts writing.
    pub(crate) fn prompt(
        &self,
        tok: &Tokenizer,
        messages: &[(String, String)],
    ) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        match self {
            Self::Gemma { bos, start, end } => {
                let (system, turns) = split_turns(messages)?;
                ids.push(*bos);
                for (index, (role, content)) in turns.iter().enumerate() {
                    let name = if role == "assistant" { "model" } else { "user" };
                    let prefix = if index == 0 { system.as_str() } else { "" };
                    ids.push(*start);
                    ids.extend(tok.encode(&format!("{name}\n{prefix}{}", content.trim()))?);
                    ids.push(*end);
                    ids.extend(tok.encode("\n")?);
                }
                ids.push(*start);
                ids.extend(tok.encode("model\n")?);
            }
            Self::Mistral {
                bos,
                start,
                end,
                eos,
            } => {
                let (system, turns) = split_turns(messages)?;
                ids.push(*bos);
                for (index, (role, content)) in turns.iter().enumerate() {
                    if role == "user" {
                        let prefix = if index == 0 { system.as_str() } else { "" };
                        ids.push(*start);
                        ids.extend(tok.encode(&format!(" {prefix}{content} "))?);
                        ids.push(*end);
                    } else {
                        ids.extend(tok.encode(content)?);
                        ids.push(*eos);
                    }
                }
            }
            Self::Zephyr { bos, eos } => {
                ids.push(*bos);
                let mut nl = "";
                for (role, content) in messages {
                    ids.extend(tok.encode(&format!("{nl}<|{role}|>\n{content}"))?);
                    ids.push(*eos);
                    nl = "\n";
                }
                ids.extend(tok.encode(&format!("{nl}<|assistant|>\n"))?);
            }
            Self::Yi { end } => {
                // Yi has an ordinary scored opening marker and an EOG
                // delimiter. SentencePiece restarts after each EOG.
                let mut text = String::new();
                for (role, content) in messages {
                    match role.as_str() {
                        "system" => text.push_str(content),
                        "user" => {
                            text.push_str("<|im_start|>user\n");
                            text.push_str(content);
                            ids.extend(tok.encode(&text)?);
                            ids.push(*end);
                            text.clear();
                            text.push_str("\n<|im_start|>assistant\n");
                        }
                        "assistant" => {
                            text.push_str(content);
                            ids.extend(tok.encode(&text)?);
                            ids.push(*end);
                            text.clear();
                            text.push('\n');
                        }
                        _ => bail!("Yi requires text chat roles"),
                    }
                }
                ids.extend(tok.encode(&text)?);
            }
            Self::DeepSeek {
                bos,
                user,
                assistant,
                eos,
            } => {
                ids.push(*bos);
                if let Some((_, system)) = messages.iter().rev().find(|(role, _)| role == "system")
                {
                    ids.extend(tok.encode(system)?);
                }
                for (role, content) in messages {
                    match role.as_str() {
                        "system" => continue,
                        "user" => {
                            ids.push(*user);
                            ids.extend(tok.encode(content)?);
                        }
                        "assistant" => {
                            let reply = content
                                .rsplit_once("</think>")
                                .map_or(content.as_str(), |(_, reply)| reply);
                            ids.push(*assistant);
                            ids.extend(tok.encode(reply)?);
                            ids.push(*eos);
                        }
                        _ => bail!("DeepSeek requires text chat roles"),
                    }
                }
                ids.push(*assistant);
            }
            Template::ChatMl {
                im_start,
                im_end,
                think,
                force_think,
                bos,
                default_system,
                closed_think,
            } => {
                let nl = tok.encode("\n")?;
                ids.extend(*bos);
                let silent = messages.first().is_none_or(|(role, _)| role != "system");
                if let Some(text) = default_system.as_ref().filter(|_| silent) {
                    ids.push(*im_start);
                    ids.extend(tok.encode(&format!("system\n{text}"))?);
                    ids.push(*im_end);
                    ids.extend_from_slice(&nl);
                }
                for (role, content) in messages {
                    ids.push(*im_start);
                    // A past answer keeps what follows its reasoning, behind
                    // an empty block, as the template does by default
                    // (`truncate_history_thinking`); one whose block is
                    // broken is passed through as it is.
                    match closed_think.filter(|_| role == "assistant") {
                        Some((open, close)) => {
                            let answer = match (
                                content.contains("<think>"),
                                content.rsplit_once("</think>"),
                            ) {
                                (true, Some((_, answer))) => Some(answer),
                                (false, None) => Some(content.as_str()),
                                _ => None,
                            };
                            ids.extend(tok.encode("assistant\n")?);
                            match answer {
                                Some(answer) => {
                                    ids.extend([open, close]);
                                    ids.extend(tok.encode(answer.trim_end())?);
                                }
                                None => ids.extend(tok.encode(content.trim())?),
                            }
                        }
                        None => ids.extend(tok.encode(&format!("{role}\n{content}"))?),
                    }
                    ids.push(*im_end);
                    ids.extend_from_slice(&nl);
                }
                ids.push(*im_start);
                ids.extend(tok.encode("assistant\n")?);
                if *force_think {
                    // The special token by id, exactly as the jinja template
                    // renders it - a vocabulary that does not type it as
                    // user-defined would have the literal text split.
                    match think {
                        Some(t) => {
                            ids.push(*t);
                            ids.extend_from_slice(&nl);
                        }
                        None => ids.extend(tok.encode("<think>\n")?),
                    }
                }
            }
            Template::Llama3 {
                bos,
                start_header,
                end_header,
                eot,
            } => {
                ids.push(*bos);
                for (role, content) in messages {
                    ids.push(*start_header);
                    ids.extend(tok.encode(role)?);
                    ids.push(*end_header);
                    ids.extend(tok.encode(&format!("\n\n{content}"))?);
                    ids.push(*eot);
                }
                ids.push(*start_header);
                ids.extend(tok.encode("assistant")?);
                ids.push(*end_header);
                ids.extend(tok.encode("\n\n")?);
            }
            Template::Glm {
                gmask,
                sop,
                system,
                user,
                assistant,
            } => {
                if let Some(g) = gmask {
                    ids.push(*g);
                }
                if let Some(s) = sop {
                    ids.push(*s);
                }
                for (role, content) in messages {
                    let role_id = match role.as_str() {
                        "system" => *system,
                        "assistant" => *assistant,
                        _ => *user,
                    };
                    ids.push(role_id);
                    ids.extend(tok.encode(&format!("\n{content}"))?);
                }
                ids.push(*assistant);
                ids.extend(tok.encode("\n")?);
            }
            Self::Nemotron {
                bos,
                system,
                turn,
                end,
                think,
            } => {
                // The system turn is always written, empty when the
                // conversation has none.
                let (instructions, turns) = match messages.split_first() {
                    Some(((role, content), rest)) if role == "system" => (content.trim(), rest),
                    _ => ("", messages),
                };
                ids.extend(*bos);
                ids.push(*system);
                ids.extend(tok.encode(&format!("System\n{instructions}\n\n"))?);
                for (role, content) in turns {
                    match role.as_str() {
                        "user" => {
                            ids.push(*turn);
                            ids.extend(tok.encode(&format!("User\n{}\n", content.trim()))?);
                        }
                        "assistant" => {
                            // History carries the answer without its reasoning.
                            let reply = content
                                .split_once("</think>")
                                .map_or(content.as_str(), |(_, reply)| reply);
                            ids.push(*turn);
                            ids.extend(tok.encode(&format!("Assistant\n{}\n", reply.trim()))?);
                            ids.push(*end);
                            ids.extend(tok.encode("\n")?);
                        }
                        // The template renders a system message only first.
                        "system" => {}
                        _ => bail!("Nemotron requires text chat roles"),
                    }
                }
                ids.push(*turn);
                ids.extend(tok.encode("Assistant\n")?);
                match think {
                    Some(t) => {
                        ids.push(*t);
                        ids.extend(tok.encode("\n")?);
                    }
                    None => ids.extend(tok.encode("<think>\n")?),
                }
            }
        }
        Ok(ids)
    }

    /// Tokens that end an assistant turn.
    pub(crate) fn stop_tokens(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut stops = Vec::new();
        match self {
            Self::Gemma { end, .. } => {
                stops.push(*end);
                stops.extend(tok.piece_id("<eos>"));
            }
            Self::Yi { end } => stops.push(*end),
            Self::DeepSeek { eos, .. } | Self::Mistral { eos, .. } | Self::Zephyr { eos, .. } => {
                stops.push(*eos)
            }
            Template::ChatMl { im_end, .. } => stops.push(*im_end),
            Template::Llama3 { eot, .. } => stops.push(*eot),
            Template::Glm { user, .. } => stops.push(*user),
            Template::Nemotron { end, .. } => stops.push(*end),
        }
        if let Some(eos) = tok.eos {
            if !stops.contains(&eos) {
                stops.push(eos);
            }
        }
        stops
    }
}

type Turn = (String, String);

/// Gemma and Mistral require alternating user and assistant turns. Fold
/// an initial system instruction into the first user turn.
fn split_turns(messages: &[Turn]) -> Result<(String, &[Turn])> {
    let (prefix, turns) = match messages.split_first() {
        Some(((role, system), rest)) if role == "system" => (format!("{system}\n\n"), rest),
        _ => (String::new(), messages),
    };
    for (i, (role, _)) in turns.iter().enumerate() {
        let expected = if i % 2 == 0 { "user" } else { "assistant" };
        if role != expected {
            bail!(
                "expected alternating chat roles, turn {} must be {expected}",
                i + 1
            );
        }
    }
    if turns.len() % 2 == 0 {
        bail!("the last chat turn must be a user message");
    }
    Ok((prefix, turns))
}

/// The system turn a ChatML template spells out for a conversation without
/// one: a string literal holding the whole turn, `'<|im_start|>system\nYou
/// are ...<|im_end|>...'`. A turn built from the client's message closes the
/// literal before the end marker and is not one.
fn fixed_system_text(source: &str) -> Option<String> {
    const OPEN: &str = "<|im_start|>system";
    source.match_indices(OPEN).find_map(|(at, _)| {
        let quote = source[..at].chars().next_back()?;
        let rest = &source[at + OPEN.len()..];
        let rest = rest.strip_prefix("\\n").or(rest.strip_prefix('\n'))?;
        let mut text = String::new();
        let mut chars = rest.char_indices();
        while let Some((i, c)) = chars.next() {
            if rest[i..].starts_with("<|im_end|>") {
                return (matches!(quote, '\'' | '"') && !text.is_empty()).then_some(text);
            }
            match c {
                '\\' => text.push(match chars.next()?.1 {
                    'n' => '\n',
                    't' => '\t',
                    other => other,
                }),
                c if c == quote => return None,
                c => text.push(c),
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use std::path::PathBuf;

    fn tok(pieces: &[&str]) -> Tokenizer {
        let mut vocab = Tokenizer::byte_level_pieces();
        vocab.extend(pieces.iter().map(|s| s.to_string()));
        let mut tok = Tokenizer::for_testing(&vocab, &[]).unwrap();
        tok.bos = Some(256);
        tok.eos = Some(257);
        tok
    }

    #[test]
    fn gemma_folds_system_into_user_and_stops_at_either_boundary() -> Result<()> {
        let tok = tok(&["<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>"]);
        let template = Template::detect(&tok)?;
        let turns = [
            ("system".into(), "Help".into()),
            ("user".into(), " Hi ".into()),
            ("assistant".into(), " Here ".into()),
            ("user".into(), "Bye".into()),
        ];
        let ids = template.prompt(&tok, &turns)?;
        assert_eq!(tok.decode(&ids), "<bos><start_of_turn>user\nHelp\n\nHi<end_of_turn>\n<start_of_turn>model\nHere<end_of_turn>\n<start_of_turn>user\nBye<end_of_turn>\n<start_of_turn>model\n");
        assert_eq!(template.stop_tokens(&tok), [259, 257]);
        assert!(template.prompt(&tok, &turns[..3]).is_err());
        assert!(template.prompt(&tok, &turns[2..]).is_err());
        Ok(())
    }

    #[test]
    fn deepseek_markers_take_precedence_and_history_omits_reasoning() -> Result<()> {
        let tok = tok(&[
            "<｜begin▁of▁sentence｜>",
            "<｜end▁of▁sentence｜>",
            "<｜User｜>",
            "<｜Assistant｜>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
        ]);
        let template = Template::detect(&tok)?;
        assert_eq!(template.name(), "deepseek");
        let ids = template.prompt(
            &tok,
            &[
                ("user".into(), "Q".into()),
                ("assistant".into(), "<think>thought</think>A".into()),
                ("user".into(), "?".into()),
            ],
        )?;
        assert_eq!(ids, [256, 258, 81, 259, 65, 257, 258, 63, 259]);
        assert_eq!(template.stop_tokens(&tok), [257]);
        Ok(())
    }

    /// The markers Yi is recognised by also occur in Nemotron 3's template,
    /// which is ChatML with a system turn that is always written.
    #[test]
    fn nemotron3_is_chatml_with_a_standing_system_turn_and_not_yi() -> Result<()> {
        let pieces = [
            "<s>",
            "</s>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
        ];
        let yi = tok(&pieces).with_chat_template(
            "{% if system_message is defined %}{{ system_message }}{% endif %}\
             {{ '<|im_start|>user\\n' + content }}",
        );
        assert_eq!(Template::detect(&yi)?.name(), "yi");

        let mut tok = tok(&pieces).with_chat_template(
            "{%- set system_message = \"\" %}\
             {%- if system_message is defined %}\
             {{- \"<|im_start|>system\\n\" + system_message }}{%- endif %}\
             {%- set content = \"<think></think>\" ~ content -%}\
             {{- '<|im_start|>user\\n' }}{{- '<|im_start|>assistant\\n<think>\\n' }}",
        );
        // Without `add_bos_token` a ChatML prompt opens with its first turn.
        let user = ("user".to_string(), "Hi".to_string());
        assert_eq!(
            tok.decode(&Template::detect(&tok)?.prompt(&tok, std::slice::from_ref(&user))?),
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n"
        );
        tok.add_bos = true;
        let mut template = Template::detect(&tok)?;
        assert_eq!(template.name(), "chatml");
        // As the server does for a template that primes the reasoning block.
        if let Template::ChatMl { force_think, .. } = &mut template {
            *force_think = true;
        }
        assert_eq!(
            tok.decode(&template.prompt(&tok, std::slice::from_ref(&user))?),
            "<s><|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
        let system = ("system".to_string(), "Be brief".to_string());
        assert_eq!(
            tok.decode(&template.prompt(&tok, &[system.clone(), user.clone()])?),
            "<s><|im_start|>system\nBe brief<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );

        // A past answer: its reasoning goes, an empty block marks the place.
        let history = |answer: &str| -> Result<String> {
            let turns = [
                user.clone(),
                ("assistant".to_string(), answer.to_string()),
                user.clone(),
            ];
            let text = tok.decode(&template.prompt(&tok, &turns)?);
            let (_, rest) = text.split_once("Hi<|im_end|>\n").unwrap();
            let (past, _) = rest.split_once("<|im_start|>user").unwrap();
            Ok(past.to_string())
        };
        assert_eq!(
            history(" Hello. ")?,
            "<|im_start|>assistant\n<think></think> Hello.<|im_end|>\n"
        );
        assert_eq!(
            history("<think>\nA greeting.\n</think>\n\nHello.\n")?,
            "<|im_start|>assistant\n<think></think>\n\nHello.<|im_end|>\n"
        );
        for broken in ["<think>\ncut off", "no opening</think>Hello."] {
            assert_eq!(
                history(&format!(" {broken} "))?,
                format!("<|im_start|>assistant\n{broken}<|im_end|>\n")
            );
        }
        // The empty block is two special tokens, not their spelling.
        let ids = template.prompt(&tok, &[user.clone(), ("assistant".into(), "Hello.".into())])?;
        let (open, close) = (
            tok.piece_id("<think>").unwrap(),
            tok.piece_id("</think>").unwrap(),
        );
        assert!(ids.windows(2).any(|pair| pair == [open, close]));
        Ok(())
    }

    /// The three ways local models write it: Qwen2.5's branch next to the one
    /// that quotes the client, SmolLM2's real line break, and no text at all.
    #[test]
    fn chatml_speaks_the_system_text_its_template_spells_out() -> Result<()> {
        let quoted = r"{{- '<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n' }}";
        let user = ("user".to_string(), "Hi".to_string());
        let asked = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n";
        for (source, text) in [
            (
                format!(r"{quoted}{{{{- '<|im_start|>system\nYou\'re Qwen.<|im_end|>\n' }}}}"),
                Some("You're Qwen."),
            ),
            (
                "{{ '<|im_start|>system\nYou are SmolLM<|im_end|>\n' }}".to_string(),
                Some("You are SmolLM"),
            ),
            (quoted.to_string(), None),
        ] {
            let tok =
                tok(&["<s>", "</s>", "<|im_start|>", "<|im_end|>"]).with_chat_template(&source);
            let template = Template::detect(&tok)?;
            assert_eq!(template.default_system(), text);
            let turn = |text: &str| format!("<|im_start|>system\n{text}<|im_end|>\n{asked}");
            assert_eq!(
                tok.decode(&template.prompt(&tok, std::slice::from_ref(&user))?),
                text.map_or(asked.to_string(), turn)
            );
            // The client's own words replace it, an empty message included.
            for own in ["Be brief", ""] {
                let turns = [("system".to_string(), own.to_string()), user.clone()];
                assert_eq!(tok.decode(&template.prompt(&tok, &turns)?), turn(own));
            }
        }
        Ok(())
    }

    #[test]
    fn nemotron_turns_ride_on_special_slots_named_by_the_template() -> Result<()> {
        let pieces = [
            "<s>",
            "</s>",
            "<SPECIAL_10>",
            "<SPECIAL_11>",
            "<SPECIAL_12>",
        ];
        // The slots alone do not make a Nemotron: a Mistral-family
        // vocabulary has them too.
        assert!(Template::detect(&tok(&pieces)).is_err());
        let tok = tok(&pieces).with_chat_template("{{- '<SPECIAL_11>User\n' + content }}");
        let template = Template::detect(&tok)?;
        assert_eq!(template.name(), "nemotron");
        let turns = [
            ("system".into(), " Be brief ".into()),
            ("user".into(), " Hi ".into()),
            ("assistant".into(), "<think>\nhm\n</think>\n\nHello".into()),
            ("user".into(), "Bye".into()),
        ];
        let ids = template.prompt(&tok, &turns)?;
        assert_eq!(
            tok.decode(&ids),
            "<s><SPECIAL_10>System\nBe brief\n\n<SPECIAL_11>User\nHi\n\
             <SPECIAL_11>Assistant\nHello\n<SPECIAL_12>\n\
             <SPECIAL_11>User\nBye\n<SPECIAL_11>Assistant\n<think>\n"
        );
        // Without a system message the system turn is still there, empty.
        let ids = template.prompt(&tok, &turns[1..2])?;
        assert_eq!(
            tok.decode(&ids),
            "<s><SPECIAL_10>System\n\n\n<SPECIAL_11>User\nHi\n<SPECIAL_11>Assistant\n<think>\n"
        );
        assert_eq!(template.think_prefix(), "<think>\n");
        assert_eq!(template.stop_tokens(&tok), [260, 257]);
        Ok(())
    }

    #[derive(Deserialize)]
    struct Reference {
        model: PathBuf,
        cases: Vec<(Vec<Turn>, Vec<u32>)>,
    }

    #[test]
    #[ignore = "requires ALLPAKA_CHAT_TEMPLATE_CASES with reference prompts"]
    fn reference_chat_template_ids() -> Result<()> {
        let Ok(path) = std::env::var("ALLPAKA_CHAT_TEMPLATE_CASES") else {
            return Ok(());
        };
        let samples: Vec<Reference> = serde_json::from_slice(&std::fs::read(path)?)?;
        assert!(!samples.is_empty());
        let mut bad = 0;
        for sample in samples {
            assert!(!sample.cases.is_empty());
            let gguf = allpaka_gguf::GgufFile::open(&sample.model)?;
            let tok = Tokenizer::from_gguf(&gguf)?;
            let template = Template::detect(&tok)?;
            let mut failed = 0;
            for (messages, expected) in &sample.cases {
                let actual = template.prompt(&tok, messages)?;
                if &actual != expected {
                    if failed == 0 {
                        eprintln!("messages {messages:?}: got {actual:?} expected {expected:?}");
                    }
                    failed += 1;
                }
            }
            eprintln!(
                "{} {} {failed}/{} mismatches",
                sample.model.display(),
                template.name(),
                sample.cases.len()
            );
            bad += failed;
        }
        assert_eq!(bad, 0);
        Ok(())
    }
}
