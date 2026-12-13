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
            if source.contains("system_message is defined") && source.contains("<|im_start|>user") {
                return Ok(Self::Yi { end: im_end });
            }
            return Ok(Template::ChatMl {
                im_start,
                im_end,
                think: tok.piece_id("<think>"),
                force_think: false,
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
        }
    }

    /// The literal prefix the assistant turn was primed with (`<think>\n`
    /// for the thinking Qwens, empty otherwise). The reply text gets it back
    /// so clients see the complete `<think>...</think>` block.
    pub(crate) fn think_prefix(&self) -> &'static str {
        match self {
            Template::ChatMl {
                force_think: true, ..
            } => "<think>\n",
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
            } => {
                let nl = tok.encode("\n")?;
                for (role, content) in messages {
                    ids.push(*im_start);
                    ids.extend(tok.encode(&format!("{role}\n{content}"))?);
                    ids.push(*im_end);
                    ids.extend_from_slice(&nl);
                }
                ids.push(*im_start);
                ids.extend(tok.encode("assistant\n")?);
                if *force_think {
                    // The special token by id, exactly as the jinja template
                    // renders it - plain BPE would split the literal text.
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
