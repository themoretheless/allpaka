//! Added tokens that a byte-level vocabulary recognises inside plain text.
//!
//! A vocabulary types its entries in `tokenizer.ggml.token_type`. Control
//! tokens (`<|im_start|>`) mean something only where a template puts them, so
//! text that happens to spell one stays text. User-defined ones (`<think>`,
//! `<tool_call>`, runs of spaces in some vocabularies) are part of what the
//! model reads and writes: they are cut out of the text as they stand, before
//! any splitting rule or merge sees it.
//!
//! The type in the file is not the last word. llama.cpp corrects a few names
//! whatever the file says, and the ids only agree if the same names are
//! corrected here.

use super::IdMap;
use std::cmp::Reverse;

const USER_DEFINED: u32 = 4;

/// Names that end a generation. Typed user-defined by some converters, but
/// text must not be able to spell one.
const ENDINGS: [&str; 24] = [
    "</s>",
    "<EOT>",
    "<end_of_turn>",
    "<end_of_utterance>",
    "<eos>",
    "<turn|>",
    "<|calls|>",
    "<|call|>",
    "<|end_of_text|>",
    "<|endoftext|>",
    "<|end|>",
    "<|eom_id|>",
    "<|eot_id|>",
    "<|eot|>",
    "<|flush|>",
    "<|ifm|im_end|>",
    "<|im_end|>",
    "<|return|>",
    "<|tool_response>",
    "<｜end▁of▁sentence｜>",
    "[EOS]",
    "[EOT]",
    "[e~[",
    "_<EOT>",
];

/// Fill-in-the-middle names by role, with the keys that name the role's token
/// outright. A file without the key has its token found by name, and a token
/// found that way is a control token.
const FILL_IN: [(&[&str], &[&str]); 6] = [
    (
        &["fim_pre_token_id", "prefix_token_id"],
        &[
            "<PRE>",
            "<fim-prefix>",
            "<fim_prefix>",
            "<|code_prefix|>",
            "<|fim_prefix|>",
            "<|plamo:fim_prefix|>",
            "<|prefix|>",
            "<｜fim▁begin｜>",
            "▁<PRE>",
        ],
    ),
    (
        &["fim_suf_token_id", "suffix_token_id"],
        &[
            "<SUF>",
            "<fim-suffix>",
            "<fim_suffix>",
            "<|code_suffix|>",
            "<|fim_suffix|>",
            "<|plamo:fim_suffix|>",
            "<|suffix|>",
            "<｜fim▁hole｜>",
            "▁<SUF>",
        ],
    ),
    (
        &["fim_mid_token_id", "middle_token_id"],
        &[
            "<MID>",
            "<fim-middle>",
            "<fim_middle>",
            "<|code_middle|>",
            "<|fim_middle|>",
            "<|middle|>",
            "<|plamo:fim_middle|>",
            "<｜fim▁end｜>",
            "▁<MID>",
        ],
    ),
    (
        &["fim_pad_token_id"],
        &["<PAD>", "<fim-pad>", "<fim_pad>", "<|fim_pad|>", "[PAD]"],
    ),
    (
        &["fim_rep_token_id"],
        &[
            "<REPO>",
            "<fim-repo>",
            "<reponame>",
            "<|fim_repo|>",
            "<|repo_name|>",
        ],
    ),
    (
        &["fim_sep_token_id"],
        &["<|file_sep|>", "<|plamo:file_separator|>"],
    ),
];

/// Names that frame a message in the harmony format: user-defined whatever the
/// file types them as.
const FRAMING: [&str; 4] = ["<|channel|>", "<|constrain|>", "<|message|>", "<|start|>"];

/// With either pair in the vocabulary `<|end|>` closes one message of several
/// instead of the generation, and joins [`FRAMING`].
const END_IS_FRAMING: [[&str; 2]; 2] = [["<|return|>", "<|call|>"], ["<|calls|>", "<|flush|>"]];

/// The added tokens of one vocabulary, longest first.
pub(super) struct AddedTokens {
    tokens: Vec<(Box<str>, u32)>,
    /// Whether any token starts with this byte: what nearly every byte of a
    /// prompt is asked, and all it is asked.
    leads: [bool; 256],
    /// Indices into `tokens` in the order of their spellings.
    by_text: Vec<u32>,
}

impl AddedTokens {
    pub(super) const fn none() -> Self {
        Self {
            tokens: Vec::new(),
            leads: [false; 256],
            by_text: Vec::new(),
        }
    }

    /// `has_key` tells whether the file carries `tokenizer.ggml.<key>`.
    pub(super) fn new(
        pieces: &[String],
        ids: &IdMap<String, u32>,
        types: Option<&[u32]>,
        has_key: impl Fn(&str) -> bool,
    ) -> Self {
        let mut tokens: Vec<(Box<str>, u32)> = Vec::new();
        let typed = types.unwrap_or_default().iter().zip(pieces).enumerate();
        for (id, (&kind, piece)) in typed {
            if kind == USER_DEFINED && !piece.is_empty() && !is_control(piece, &has_key) {
                tokens.push((piece.as_str().into(), id as u32));
            }
        }
        let ends_message = END_IS_FRAMING
            .iter()
            .any(|pair| pair.iter().all(|&name| ids.contains_key(name)));
        let framing = FRAMING.into_iter().chain(ends_message.then_some("<|end|>"));
        for name in framing {
            if let Some(&id) = ids.get(name) {
                if tokens.iter().all(|&(_, known)| known != id) {
                    tokens.push((name.into(), id));
                }
            }
        }
        // Equal lengths go by id. The reference leaves their order to an
        // unstable sort, which only shows where two of them overlap.
        tokens.sort_by_key(|(text, _)| Reverse(text.len()));
        let mut leads = [false; 256];
        for (text, _) in &tokens {
            leads[text.as_bytes()[0] as usize] = true;
        }
        let mut by_text: Vec<u32> = (0..tokens.len() as u32).collect();
        by_text.sort_by_key(|&rank| &tokens[rank as usize].0);
        Self {
            tokens,
            leads,
            by_text,
        }
    }

    /// Spelling and id of every added token.
    pub(super) fn iter(&self) -> impl Iterator<Item = (&str, u32)> {
        self.tokens.iter().map(|(text, id)| (&**text, *id))
    }

    /// The added tokens in `text` as `(start, end, id)`, in text order and
    /// without overlaps. Nothing is allocated for text that spells none.
    ///
    /// A longer token takes its place before any shorter one is looked for,
    /// even one that starts earlier: with `ab` and `bcd`, `abcd` is `a`, `bcd`.
    pub(super) fn find(&self, text: &str) -> Vec<(usize, usize, u32)> {
        if self.tokens.is_empty() {
            return Vec::new();
        }
        let raw = text.as_bytes();
        let mut found: Vec<(u32, usize)> = Vec::new();
        for (at, &lead) in raw.iter().enumerate() {
            if self.leads[lead as usize] {
                self.at(&raw[at..], |rank| found.push((rank, at)));
            }
        }
        if found.is_empty() {
            return Vec::new();
        }
        found.sort_unstable();
        let mut taken = vec![false; raw.len()];
        let mut out = Vec::with_capacity(found.len());
        for (rank, start) in found {
            let (spelling, id) = &self.tokens[rank as usize];
            let end = start + spelling.len();
            // Whatever is taken is at least this long, so an overlap covers
            // one of the two ends.
            if !taken[start] && !taken[end - 1] {
                taken[start..end].fill(true);
                out.push((start, end, *id));
            }
        }
        out.sort_unstable();
        out
    }

    /// Every token that `raw` starts with.
    fn at(&self, raw: &[u8], mut emit: impl FnMut(u32)) {
        let spelling = |rank: u32| self.tokens[rank as usize].0.as_bytes();
        // The tokens that agree with `raw` so far are neighbours in this
        // order, the ones that end here in front.
        let mut agree = &self.by_text[..];
        for depth in 0..=raw.len() {
            while let Some((&rank, rest)) = agree.split_first() {
                if spelling(rank).len() > depth {
                    break;
                }
                emit(rank);
                agree = rest;
            }
            let Some(&next) = raw.get(depth).filter(|_| !agree.is_empty()) else {
                return;
            };
            let from = agree.partition_point(|&rank| spelling(rank)[depth] < next);
            let to = agree.partition_point(|&rank| spelling(rank)[depth] <= next);
            agree = &agree[from..to];
        }
    }
}

/// Whether a user-defined entry of this name is a control token after all.
fn is_control(piece: &str, has_key: impl Fn(&str) -> bool) -> bool {
    ENDINGS.contains(&piece)
        || FILL_IN
            .iter()
            .any(|(keys, names)| names.contains(&piece) && !keys.iter().any(|key| has_key(key)))
}

#[cfg(test)]
mod tests {
    use super::super::id_map;
    use super::*;

    fn added(entries: &[(&str, u32)], keys: &[&str]) -> AddedTokens {
        let pieces: Vec<String> = entries.iter().map(|&(text, _)| text.to_owned()).collect();
        let types: Vec<u32> = entries.iter().map(|&(_, kind)| kind).collect();
        let mut ids = id_map(pieces.len());
        for (id, piece) in pieces.iter().enumerate() {
            ids.insert(piece.clone(), id as u32);
        }
        AddedTokens::new(&pieces, &ids, Some(&types), |key| keys.contains(&key))
    }

    #[test]
    fn longer_tokens_take_their_place_first() {
        let tokens = added(&[("ab", 4), ("bcd", 4), ("bc", 4)], &[]);
        assert_eq!(tokens.find("abcd"), [(1, 4, 1)]);
        // Of equal length the lower id goes first.
        assert_eq!(tokens.find("abc"), [(0, 2, 0)]);
        assert_eq!(tokens.find("ab bcd ab"), [(0, 2, 0), (3, 6, 1), (7, 9, 0)]);
        // Length is counted in bytes: the second token is shorter in letters.
        let tokens = added(&[("abcde", 4), ("eяяя", 4)], &[]);
        assert_eq!(tokens.find("abcdeяяя"), [(4, 11, 1)]);
    }

    #[test]
    fn repeats_do_not_overlap() {
        let tokens = added(&[("  ", 4), ("   ", 4)], &[]);
        assert_eq!(tokens.find("       "), [(0, 3, 1), (3, 6, 1)]);
        assert_eq!(tokens.find("     "), [(0, 3, 1), (3, 5, 0)]);
        assert_eq!(tokens.find("a b"), []);
    }

    #[test]
    fn a_fill_in_name_is_user_defined_only_under_its_key() {
        let entries = [("<|fim_prefix|>", 4), ("<|fim_suffix|>", 4)];
        let text = "<|fim_prefix|><|fim_suffix|>";
        assert_eq!(added(&entries, &[]).find(text), []);
        for key in ["fim_pre_token_id", "prefix_token_id"] {
            assert_eq!(added(&entries, &[key]).find(text), [(0, 14, 0)]);
        }
    }

    #[test]
    fn framing_names_outrank_their_type() {
        let text = "<|start|><|end|>";
        assert_eq!(
            added(&[("<|start|>", 3), ("<|end|>", 4)], &[]).find(text),
            [(0, 9, 0)]
        );
        let pair = [
            ("<|start|>", 3),
            ("<|end|>", 3),
            ("<|return|>", 3),
            ("<|call|>", 3),
        ];
        assert_eq!(added(&pair, &[]).find(text), [(0, 9, 0), (9, 16, 1)]);
        // One of the pair is not enough.
        assert_eq!(added(&pair[..3], &[]).find(text), [(0, 9, 0)]);
    }
}
