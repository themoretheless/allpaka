//! SentencePiece's scored BPE over Unicode symbols. Keep user-defined pieces
//! intact before replacing spaces, and fall back to raw bytes for unknown text.
use super::{id_map, PrefixIndex, Tokenizer};
use anyhow::{ensure, Context, Result};
use std::{cmp::Reverse, collections::BinaryHeap};

pub(super) struct SentencePiece {
    priorities: Vec<Option<u32>>,
    // Only the bucket for the current byte is searched, longest pieces first.
    users: Vec<Vec<u32>>,
    pub(super) add_prefix: bool,
}

fn byte_piece(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    (hex.len() == 2)
        .then(|| u8::from_str_radix(hex, 16).ok())
        .flatten()
}

// Monotone representation of finite scores for an integer max heap.
fn priority(x: f32) -> u32 {
    if x < 0.0 {
        !x.to_bits()
    } else if x == 0.0 {
        1 << 31
    } else {
        x.to_bits() | 1 << 31
    }
}

impl Tokenizer {
    pub(super) fn scored_vocab(
        pieces: Vec<String>,
        scores: &[f32],
        types: Option<&[u32]>,
        add_prefix: bool,
    ) -> Result<Self> {
        ensure!(
            scores.len() == pieces.len() && types.is_none_or(|t| t.len() == pieces.len()),
            "invalid SentencePiece vocabulary lengths"
        );
        let mut ids = id_map(pieces.len());
        let mut priorities = Vec::with_capacity(pieces.len());
        let mut users = vec![Vec::new(); 256];
        let mut byte_vocab_id = [u32::MAX; 256];
        let mut piece_bytes: Vec<Box<[u8]>> = Vec::with_capacity(pieces.len());
        let mut first_bytes = Vec::with_capacity(pieces.len());
        for (i, piece) in pieces.iter().enumerate() {
            let kind =
                types.map_or_else(|| if byte_piece(piece).is_some() { 6 } else { 1 }, |t| t[i]);
            ids.insert(piece.clone(), i as u32);
            ensure!(
                scores[i].is_finite(),
                "non-finite SentencePiece score at {i}"
            );
            priorities.push((kind == 1).then(|| priority(scores[i])));
            let bytes = match kind {
                6 => {
                    let byte = byte_piece(piece).context("invalid byte fallback token")?;
                    byte_vocab_id[byte as usize] = i as u32;
                    vec![byte]
                }
                4 => {
                    let first = piece
                        .as_bytes()
                        .first()
                        .context("empty user-defined token")?;
                    users[*first as usize].push(i as u32);
                    piece.as_bytes().to_vec()
                }
                _ => piece.replace('▁', " ").into_bytes(),
            };
            first_bytes.push(bytes.first().copied().unwrap_or_default());
            piece_bytes.push(bytes.into_boxed_slice());
        }
        for list in &mut users {
            list.sort_by_key(|&id| Reverse(pieces[id as usize].len()));
        }
        Ok(Self {
            chat_template: None,
            sentencepiece: Some(SentencePiece {
                priorities,
                users,
                add_prefix,
            }),
            prefix: PrefixIndex::from_first_bytes(&first_bytes),
            pieces,
            piece_bytes,
            first_bytes,
            ids,
            merges: id_map(0),
            byte_sym: [0; 256],
            byte_vocab_id,
            // A scored vocabulary has cutting rules of its own.
            pre: super::PreTokenizer::Whitespace,
            whole_pieces: false,
            added: super::AddedTokens::none(),
            eos: None,
            bos: None,
            add_bos: false,
        })
    }
}

#[derive(Clone, Copy)]
struct Symbol {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

type Candidates = BinaryHeap<(u32, Reverse<usize>, usize, usize)>;
impl SentencePiece {
    pub(super) fn encode(
        &self,
        vocab: &Tokenizer,
        text: &str,
        add_prefix: bool,
    ) -> Result<Vec<u32>> {
        let mut output = Vec::new();
        let mut raw = 0;
        let mut at = 0;
        while at < text.len() {
            let remaining = &text[at..];
            let bucket = &self.users[text.as_bytes()[at] as usize];
            if let Some(&id) = bucket
                .iter()
                .find(|&&i| remaining.starts_with(&vocab.pieces[i as usize]))
            {
                self.segment(vocab, &text[raw..at], add_prefix && raw == 0, &mut output)?;
                output.push(id);
                at += vocab.pieces[id as usize].len();
                raw = at;
            } else {
                at += remaining.chars().next().unwrap().len_utf8();
            }
        }
        self.segment(vocab, &text[raw..], add_prefix && raw == 0, &mut output)?;
        Ok(output)
    }

    fn normal(&self, vocab: &Tokenizer, text: &str) -> Option<(u32, u32)> {
        let token = *vocab.ids.get(text)?;
        Some((token, self.priorities[token as usize]?))
    }

    fn segment(
        &self,
        vocab: &Tokenizer,
        raw: &str,
        prefix: bool,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        if raw.is_empty() {
            return Ok(());
        }
        let mut text = String::with_capacity(raw.len());
        if prefix {
            text.push('▁')
        }
        text.extend(raw.chars().map(|c| if c == ' ' { '▁' } else { c }));
        let mut symbols: Vec<_> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, ch))| {
                let end = start + ch.len_utf8();
                Symbol {
                    start,
                    end,
                    prev: i.checked_sub(1),
                    next: (end < text.len()).then_some(i + 1),
                }
            })
            .collect();
        let mut heap = Candidates::new();
        let offer = |heap: &mut Candidates, symbols: &[Symbol], left: usize| {
            let item = symbols[left];
            if let Some(right) = item.next {
                let end = symbols[right].end;
                if let Some((_, score)) = self.normal(vocab, &text[item.start..end]) {
                    heap.push((score, Reverse(left), right, end));
                }
            }
        };
        for i in 0..symbols.len() {
            offer(&mut heap, &symbols, i);
        }
        // Prefer the highest scoring adjacency, then its earliest starting
        // point. A removed symbol has no next link. Compare both boundaries
        // to reject an offer if the right side grew while it was queued.
        while let Some((_, Reverse(left), right, end)) = heap.pop() {
            if symbols[left].next != Some(right) || symbols[right].end != end {
                continue;
            }
            let next = symbols[right].next.take();
            symbols[left].end = end;
            symbols[left].next = next;
            if let Some(index) = next {
                symbols[index].prev = Some(left);
            }
            if let Some(prev) = symbols[left].prev {
                offer(&mut heap, &symbols, prev)
            }
            offer(&mut heap, &symbols, left);
        }
        let mut current = Some(0);
        while let Some(i) = current {
            let item = symbols[i];
            let piece = &text[item.start..item.end];
            if let Some((token, _)) = self.normal(vocab, piece) {
                out.push(token);
            } else {
                for byte in piece.bytes() {
                    let token = vocab.byte_vocab_id[byte as usize];
                    ensure!(token != u32::MAX, "missing byte fallback for 0x{byte:02x}");
                    out.push(token);
                }
            }
            current = item.next;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn vocab(prefix: bool) -> Tokenizer {
        let mut pieces: Vec<_> = (0..256).map(|n| format!("<0x{n:02X}>")).collect();
        let mut scores = vec![0.0; 256];
        let mut kinds = vec![6; 256];
        for (p, score, kind) in [
            ("a", -20., 1),
            ("b", -20., 1),
            ("c", -20., 1),
            ("ab", -2., 1),
            ("bc", -1., 1),
            ("aa", -1., 1),
            ("▁", -1., 1),
            ("  ", -1., 4),
            ("   ", -1., 4),
            ("<a>", 0., 3),
        ] {
            pieces.push(p.into());
            scores.push(score);
            kinds.push(kind);
        }
        Tokenizer::scored_vocab(pieces, &scores, Some(&kinds), prefix).unwrap()
    }
    #[test]
    fn priorities_ties_unknown_characters_and_reserved_pieces() {
        let t = vocab(false);
        assert_eq!(t.encode("abc").unwrap(), [256, 260]);
        assert_eq!(t.encode("aaa").unwrap(), [261, 256]);
        assert_eq!(t.encode("a   b").unwrap(), [256, 264, 257]);
        assert!(!t.encode("<a>").unwrap().contains(&265));
        let s = "abc  a   𐀀👋🤷🏾‍♀️\0\n";
        assert_eq!(t.decode(&t.encode(s).unwrap()), s);
        assert_eq!(t.first_bytes()[262], b' ');
        assert_eq!(*t.piece_table()[255], [255]);
    }
    #[test]
    fn automatic_prefix_only_applies_to_new_segments() {
        let t = vocab(true);
        assert_eq!(t.encode("ab").unwrap(), [262, 259]);
        assert_eq!(t.encode_continuation("ab").unwrap(), [259]);
        assert!(t.encode("").unwrap().is_empty());
        assert_eq!(t.decode(&[262, 259]), "ab");
    }
    #[test]
    fn invalid_score_table_is_rejected() {
        assert!(Tokenizer::scored_vocab(vec!["a".into()], &[], None, true).is_err());
        assert!(Tokenizer::scored_vocab(vec!["a".into()], &[f32::NAN], None, true).is_err());
        assert!(Tokenizer::scored_vocab(vec!["a".into()], &[0.], Some(&[6]), true).is_err());
    }
}
