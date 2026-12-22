//! Byte-level BPE (including Qwen and Llama 3) and scored SentencePiece
//! BPE (including Gemma 3, Mistral and Yi).
//!
//! Everything comes from the GGUF itself - vocabulary pieces and merge ranks -
//! so there is no external tokenizer file to drift out of sync with the
//! weights.
//!
//! Byte-level BPE cuts a text into pieces before it merges anything, and
//! merges never cross a cut. Which cuts is a property of the vocabulary: the
//! file names its rule set in `tokenizer.ggml.pre`, and the `pretokenizer`
//! module applies the rules llama.cpp does for that name, down to runs of
//! spaces, indentation and digit grouping, so plain text gets the ids the
//! reference gives it. A name this module does not know falls back to
//! cutting at whitespace only, which agrees on ordinary prose and not beyond.
//!
//! Tokens the vocabulary types as user-defined (`<think>`, `<tool_call>`) are
//! recognised in the text. Control tokens are not: templates insert them by id.

use crate::id_hash::{id_map, IdMap};
use anyhow::{bail, Context, Result};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
mod added;
mod pretokenizer;
#[cfg(test)]
mod reference;
mod sentencepiece;
mod unicode;

use added::AddedTokens;
use pretokenizer::PreTokenizer;

/// One entry of the merge queue: the rank that queued it, the two positions, and the
/// two symbols that were adjacent there. A stale entry is dropped by comparing the
/// symbols, which is cheaper than looking the pair up again on pop.
type MergeQueue = BinaryHeap<(Reverse<usize>, Reverse<usize>, usize, usize, u32, u32)>;

pub struct Tokenizer {
    sentencepiece: Option<sentencepiece::SentencePiece>,
    chat_template: Option<Box<str>>,
    pieces: Vec<String>,
    piece_bytes: Vec<Box<[u8]>>,
    /// Vocabulary ids grouped by the leading raw byte of their piece.
    /// Leading raw byte of each piece, flattened so a scan over the whole
    /// vocabulary reads one byte per id instead of chasing each piece.
    first_bytes: Vec<u8>,
    prefix: PrefixIndex,
    ids: IdMap<String, u32>,
    /// Merge table indexed by `(left_sym, right_sym) -> (rank, merged_sym)`.
    /// Eliminates all per-step string formatting and hashing during BPE encoding.
    merges: IdMap<(u32, u32), (usize, u32)>,
    /// Precomputed symbol ID for each raw byte `0..256` after `BYTE_TO_CHAR` mapping.
    byte_sym: [u32; 256],
    /// Precomputed vocabulary token ID for each raw byte `0..256` (`u32::MAX` if absent).
    byte_vocab_id: [u32; 256],
    /// Where a text is cut before merging: the file's `tokenizer.ggml.pre`.
    pre: PreTokenizer,
    /// A piece that is a vocabulary entry as a whole is that token, whatever
    /// the merge table would have made of it. Set by the same rule name.
    whole_pieces: bool,
    /// Tokens cut out of a text as they stand, before it is split.
    added: AddedTokens,
    pub eos: Option<u32>,
    pub bos: Option<u32>,
    /// The file's `add_bos_token`: every prompt opens with [`Self::bos`]. A
    /// template that names its own opening marker ignores this; ChatML,
    /// which names none, goes by it.
    pub add_bos: bool,
}

/// Token ids bucketed by the first raw byte of their piece, so a constrained
/// decode step can take the tokens starting with a given byte as one slice.
///
/// Byte-level BPE scatters the multi-byte pieces of a byte through the whole
/// table, so no run of ids shares a leading byte: the buckets have to be built,
/// not assumed. Ids inside a bucket stay ascending, which keeps the probe order
/// of a vocabulary walk monotonic in memory.
#[derive(Debug, Clone)]
pub struct PrefixIndex {
    starts: [u32; 257],
    ids: Vec<u32>,
}

impl PrefixIndex {
    /// Counting sort of `first_bytes` into `ids` plus 257 bucket boundaries.
    pub fn from_first_bytes(first_bytes: &[u8]) -> Self {
        let mut counts = [0u32; 256];
        for &byte in first_bytes {
            counts[byte as usize] += 1;
        }
        let mut starts = [0u32; 257];
        for byte in 0..256 {
            starts[byte + 1] = starts[byte] + counts[byte];
        }
        let mut next = starts[..256].to_vec();
        let mut ids = vec![0u32; first_bytes.len()];
        for (token, &byte) in first_bytes.iter().enumerate() {
            let slot = &mut next[byte as usize];
            ids[*slot as usize] = token as u32;
            *slot += 1;
        }
        Self { starts, ids }
    }

    /// Every token whose piece starts with `byte`, in ascending id order.
    #[inline]
    pub fn bucket(&self, byte: u8) -> &[u32] {
        let (lo, hi) = (
            self.starts[byte as usize] as usize,
            self.starts[byte as usize + 1] as usize,
        );
        &self.ids[lo..hi]
    }
}

const BYTE_TO_CHAR: [char; 256] = byte_to_char_table();
const CHAR_TO_BYTE: [u16; 512] = char_to_byte_table();

impl Tokenizer {
    pub fn from_gguf(f: &allpaka_gguf::GgufFile) -> Result<Self> {
        let pieces: Vec<String> = f
            .vocab_tokens()
            .context("GGUF carries no tokenizer.ggml.tokens; cannot tokenise text")?
            .to_vec();
        let mut tokenizer = match (f.meta_str("tokenizer.ggml.model"), f.vocab_scores()) {
            (Some("llama"), Some(scores)) => Self::scored_vocab(
                pieces,
                scores,
                f.meta_u32_arr("tokenizer.ggml.token_type"),
                f.meta_bool("tokenizer.ggml.add_space_prefix")
                    .unwrap_or(true),
            )?,
            _ => {
                let merge_rules = f
                    .merges()
                    .context("GGUF carries no tokenizer.ggml.merges")?;
                let mut tokenizer = Self::assemble(pieces, merge_rules.to_vec())?;
                (tokenizer.pre, tokenizer.whole_pieces) =
                    PreTokenizer::from_name(f.meta_str("tokenizer.ggml.pre"));
                let size = tokenizer.pieces.len();
                tokenizer.add_tokens(f.meta_u32_arr("tokenizer.ggml.token_type"), |key| {
                    f.meta_u32(&format!("tokenizer.ggml.{key}"))
                        .is_some_and(|id| (id as usize) < size)
                });
                tokenizer
            }
        };
        tokenizer.chat_template = f.meta_str("tokenizer.chat_template").map(Into::into);
        tokenizer.eos = f.meta_u32("tokenizer.ggml.eos_token_id");
        tokenizer.bos = f.meta_u32("tokenizer.ggml.bos_token_id");
        // llama.cpp's defaults when the key is absent: a scored vocabulary
        // opens with BOS, a byte-level one does not.
        tokenizer.add_bos = f
            .meta_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(tokenizer.sentencepiece.is_some());
        Ok(tokenizer)
    }

    /// A tokenizer over a caller-supplied vocabulary and merge list, with no file
    /// behind it. Tests in this workspace and in the CLI need a real merge table -
    /// nothing else exercises the encoding path - and writing a GGUF for each of
    /// them would be the slower way to say the same thing.
    ///
    /// It cuts text at whitespace only, as a file with an unknown
    /// `tokenizer.ggml.pre` does; [`Self::with_pre_tokenizer`] picks a rule set.
    pub fn for_testing(pieces: &[String], merge_rules: &[String]) -> Result<Self> {
        Self::assemble(pieces.to_vec(), merge_rules.to_vec())
    }

    /// The chat template text a GGUF would have carried, for a tokenizer
    /// built by [`Self::for_testing`]: some conventions are told apart by
    /// that text alone.
    #[must_use]
    pub fn with_chat_template(mut self, source: &str) -> Self {
        self.chat_template = Some(source.into());
        self
    }

    /// The rule set a GGUF with this `tokenizer.ggml.pre` would have selected
    /// (`None` for a file without the key), for a tokenizer built by
    /// [`Self::for_testing`].
    #[must_use]
    pub fn with_pre_tokenizer(mut self, name: Option<&str>) -> Self {
        (self.pre, self.whole_pieces) = PreTokenizer::from_name(name);
        self
    }

    /// The entry types a GGUF would have carried in `tokenizer.ggml.token_type`,
    /// for a tokenizer built by [`Self::for_testing`]: 1 normal, 3 control,
    /// 4 user-defined.
    #[must_use]
    pub fn with_token_types(mut self, types: &[u32]) -> Self {
        self.add_tokens(Some(types), |_| false);
        self
    }

    fn add_tokens(&mut self, types: Option<&[u32]>, has_key: impl Fn(&str) -> bool) {
        self.added = AddedTokens::new(&self.pieces, &self.ids, types, has_key);
        // An added token is spelled as it reads, not in the byte alphabet.
        // The two differ only outside ASCII.
        let mut leads_changed = false;
        for (text, id) in self.added.iter() {
            let id = id as usize;
            if *self.piece_bytes[id] != *text.as_bytes() {
                self.piece_bytes[id] = text.as_bytes().into();
                leads_changed |= self.first_bytes[id] != text.as_bytes()[0];
                self.first_bytes[id] = text.as_bytes()[0];
            }
        }
        if leads_changed {
            self.prefix = PrefixIndex::from_first_bytes(&self.first_bytes);
        }
    }

    /// The construction behind both entry points: reverse index, symbol numbering,
    /// byte tables, the flattened piece bytes and the leading-byte buckets.
    fn assemble(pieces: Vec<String>, merge_rules: Vec<String>) -> Result<Self> {
        let mut ids: IdMap<String, u32> = id_map(pieces.len());
        for (i, p) in pieces.iter().enumerate() {
            ids.insert(p.clone(), i as u32);
        }

        // Symbols: ids below `pieces.len()` are vocabulary tokens and look up in
        // `ids` directly; only the intermediate pieces a merge produces that the
        // file does not carry get their own entries. Copying the whole vocabulary
        // map to seed this (the old shape) allocated ~150k strings per model load
        // to duplicate data that was already there.
        let mut extra: IdMap<String, u32> = id_map(0);
        let mut next_sym = pieces.len() as u32;
        let mut intern_sym =
            |s: &str, ids: &IdMap<String, u32>, extra: &mut IdMap<String, u32>| -> u32 {
                if let Some(&id) = ids.get(s) {
                    return id;
                }
                if let Some(&id) = extra.get(s) {
                    return id;
                }
                let id = next_sym;
                next_sym += 1;
                extra.insert(s.to_owned(), id);
                id
            };

        let mut byte_sym = [0u32; 256];
        let mut byte_vocab_id = [u32::MAX; 256];
        let mut single_buf = [0u8; 4];
        for b in 0..256 {
            let ch = BYTE_TO_CHAR[b];
            let s: &str = ch.encode_utf8(&mut single_buf);
            byte_sym[b] = intern_sym(s, &ids, &mut extra);
            if let Some(&vid) = ids.get(s) {
                byte_vocab_id[b] = vid;
            }
        }

        let mut merges: IdMap<(u32, u32), (usize, u32)> = id_map(merge_rules.len());
        let mut merged_buf = String::with_capacity(32);
        for (rank, rule) in merge_rules.iter().enumerate() {
            let (left, right) = rule
                .split_once(' ')
                .with_context(|| format!("malformed merge rule {rule:?}"))?;
            let l_sym = intern_sym(left, &ids, &mut extra);
            let r_sym = intern_sym(right, &ids, &mut extra);
            merged_buf.clear();
            merged_buf.push_str(left);
            merged_buf.push_str(right);
            let m_sym = intern_sym(&merged_buf, &ids, &mut extra);
            merges.entry((l_sym, r_sym)).or_insert((rank, m_sym));
        }

        let char_to_byte = &CHAR_TO_BYTE;
        let mut piece_bytes = Vec::with_capacity(pieces.len());
        let mut first_bytes = Vec::with_capacity(pieces.len());
        let mut buf = Vec::with_capacity(16);
        let mut utf8_tmp = [0u8; 4];
        for piece in &pieces {
            buf.clear();
            for ch in piece.chars() {
                let code = ch as usize;
                if code < char_to_byte.len() && char_to_byte[code] != u16::MAX {
                    buf.push(char_to_byte[code] as u8);
                } else {
                    buf.extend_from_slice(ch.encode_utf8(&mut utf8_tmp).as_bytes());
                }
            }
            first_bytes.push(*buf.first().unwrap_or(&0));
            piece_bytes.push(buf.as_slice().into());
        }
        let prefix = PrefixIndex::from_first_bytes(&first_bytes);

        Ok(Self {
            sentencepiece: None,
            chat_template: None,
            eos: None,
            bos: None,
            add_bos: false,
            pieces,
            piece_bytes,
            first_bytes,
            prefix,
            ids,
            merges,
            byte_sym,
            byte_vocab_id,
            pre: PreTokenizer::Whitespace,
            whole_pieces: false,
            added: AddedTokens::none(),
        })
    }

    #[inline]
    /// The 256 single-byte pieces a byte-level vocabulary carries, in id order.
    /// Tests that need a working `Tokenizer` without a model file start here.
    pub fn byte_level_pieces() -> Vec<String> {
        (0..256)
            .map(|b| {
                let mut buf = [0u8; 4];
                BYTE_TO_CHAR[b].encode_utf8(&mut buf).to_owned()
            })
            .collect()
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// The GGUF chat template, for identifying model-specific text conventions.
    /// This is data from the model file, never code to execute.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    /// The id of an exact piece, used for special tokens like `<|im_start|>`.
    pub fn piece_id(&self, piece: &str) -> Option<u32> {
        self.ids.get(piece).copied()
    }

    /// Encode plain text. User-defined tokens spelled in it are recognised;
    /// control tokens are not, templates insert those by id.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if let Some(spm) = &self.sentencepiece {
            return spm.encode(self, text, spm.add_prefix);
        }
        let mut out = Vec::new();
        let mut scratch = Scratch::default();
        let mut kinds = Vec::new();
        unicode::classify(text, &mut kinds);
        let raw = text.as_bytes();
        // Each stretch between added tokens is split as a text of its own.
        let mut plain = |from: usize, to: usize, out: &mut Vec<u32>| {
            let raw = &raw[from..to];
            self.pre.split(raw, &kinds[from..to], |lo, hi| {
                self.encode_segment(&raw[lo..hi], out, &mut scratch)
            })
        };
        let mut at = 0;
        for (start, end, id) in self.added.find(text) {
            plain(at, start, &mut out)?;
            out.push(id);
            at = end;
        }
        plain(at, raw.len(), &mut out)?;
        Ok(out)
    }

    /// Continue an already delimited fragment without adding SentencePiece's
    /// synthetic initial space (e.g. after an explicit template marker).
    pub fn encode_continuation(&self, text: &str) -> Result<Vec<u32>> {
        if let Some(spm) = &self.sentencepiece {
            spm.encode(self, text, false)
        } else {
            self.encode(text)
        }
    }

    fn encode_segment(&self, raw: &[u8], out: &mut Vec<u32>, scratch: &mut Scratch) -> Result<()> {
        let n = raw.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            let b = raw[0] as usize;
            let vid = self.byte_vocab_id[b];
            if vid == u32::MAX {
                bail!("byte piece {:?} missing from vocab", BYTE_TO_CHAR[b]);
            }
            out.push(vid);
            return Ok(());
        }
        if self.whole_pieces {
            // The vocabulary is keyed by the printable spelling of a piece.
            let spelling = &mut scratch.spelling;
            spelling.clear();
            spelling.extend(raw.iter().map(|&b| BYTE_TO_CHAR[b as usize]));
            if let Some(&id) = self.ids.get(spelling.as_str()) {
                out.push(id);
                return Ok(());
            }
        }

        let mut syms = std::mem::take(&mut scratch.syms);
        syms.clear();
        syms.extend(raw.iter().map(|&b| self.byte_sym[b as usize]));
        // prev, next and span_end of every position, in one table.
        //
        // Three vectors of usize meant three allocations and 24 bytes per input
        // byte on each prompt encode; one table of u32 triples is 12 bytes and one
        // allocation, and a segment longer than 4 GiB cannot reach this code anyway
        // because the request caps it far below that.
        let last = n as u32 - 1;
        let mut links = std::mem::take(&mut scratch.links);
        links.clear();
        links.resize(n, [0u32.wrapping_sub(1), 0, 0]);
        for (i, slot) in links.iter_mut().enumerate() {
            let i = i as u32;
            *slot = [
                i.wrapping_sub(1),
                if i < last { i + 1 } else { u32::MAX },
                i + 1,
            ];
        }

        // Priority queue of candidate merges: (Reverse(rank), Reverse(left_pos), left_pos, right_pos, left_sym, right_sym)
        let mut heap = std::mem::take(&mut scratch.heap);
        heap.clear();
        for i in 0..(n - 1) {
            let l_sym = syms[i];
            let r_sym = syms[i + 1];
            if let Some(&(rank, _)) = self.merges.get(&(l_sym, r_sym)) {
                heap.push((Reverse(rank), Reverse(i), i, i + 1, l_sym, r_sym));
            }
        }

        while let Some((Reverse(_rank), Reverse(_), i, j, l_sym, r_sym)) = heap.pop() {
            if links[i][1] != j as u32 || syms[i] != l_sym || syms[j] != r_sym {
                continue;
            }
            let &(_, merged_sym) = self
                .merges
                .get(&(l_sym, r_sym))
                .expect("validated merge pair must exist");
            syms[i] = merged_sym;
            syms[j] = u32::MAX;
            links[i][2] = links[j][2];
            let nx = links[j][1];
            links[i][1] = nx;
            if nx != u32::MAX {
                links[nx as usize][0] = i as u32;
            }

            let p = links[i][0];
            if p != u32::MAX {
                let pi = p as usize;
                let pl_sym = syms[pi];
                if let Some(&(r, _)) = self.merges.get(&(pl_sym, merged_sym)) {
                    heap.push((Reverse(r), Reverse(pi), pi, i, pl_sym, merged_sym));
                }
            }
            if nx != u32::MAX {
                let nr_sym = syms[nx as usize];
                if let Some(&(r, _)) = self.merges.get(&(merged_sym, nr_sym)) {
                    heap.push((Reverse(r), Reverse(i), i, nx as usize, merged_sym, nr_sym));
                }
            }
        }
        let vocab_len = self.pieces.len() as u32;
        let mut at = 0u32;
        while at != u32::MAX {
            let i = at as usize;
            let sym = syms[i];
            if sym < vocab_len {
                out.push(sym);
            } else {
                for &b in &raw[i..links[i][2] as usize] {
                    let vid = self.byte_vocab_id[b as usize];
                    if vid == u32::MAX {
                        bail!(
                            "byte piece {:?} missing from vocab",
                            BYTE_TO_CHAR[b as usize]
                        );
                    }
                    out.push(vid);
                }
            }
            at = links[i][1];
        }
        scratch.syms = syms;
        scratch.links = links;
        scratch.heap = heap;
        Ok(())
    }

    /// The whole vocabulary as raw bytes, indexed by token id.
    pub fn piece_table(&self) -> &[Box<[u8]>] {
        &self.piece_bytes
    }

    /// The vocabulary grouped by the leading raw byte of each piece.
    /// Leading byte of every vocabulary piece, indexed by token id.
    pub fn first_bytes(&self) -> &[u8] {
        &self.first_bytes
    }

    /// The vocabulary grouped by the leading raw byte of each piece.
    pub fn prefix(&self) -> &PrefixIndex {
        &self.prefix
    }

    /// Append the raw decoded bytes of a single token to `bytes`.
    #[inline]
    pub fn append_token_bytes(&self, token: u32, bytes: &mut Vec<u8>) {
        if let Some(pb) = self.piece_bytes.get(token as usize) {
            bytes.extend_from_slice(pb);
        }
    }

    /// Decode ids to text. Unknown ids render as nothing rather than failing:
    /// decode is for humans, and a hole beats an abort mid-generation.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            if let Some(pb) = self.piece_bytes.get(t as usize) {
                bytes.extend_from_slice(pb);
            }
        }
        if self.sentencepiece.as_ref().is_some_and(|s| s.add_prefix) && bytes.first() == Some(&b' ')
        {
            bytes.remove(0);
        }
        match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
        }
    }

    /// Round-trip sanity used by loading code: encode must invert decode on
    /// the byte alphabet.
    pub fn self_check(&self) -> Result<()> {
        let text = "hello world";
        let ids = self.encode(text)?;
        if self.decode(&ids) != text {
            bail!("tokenizer failed to round-trip {text:?}");
        }
        Ok(())
    }
}

/// Reusable workspace for one encode call: the symbol list, the neighbour links,
/// the merge queue and the spelling of the piece being looked up. A prompt is
/// thousands of pieces, and allocating three vectors per piece cost more than the
/// merging itself.
#[derive(Default)]
struct Scratch {
    syms: Vec<u32>,
    links: Vec<[u32; 3]>,
    heap: MergeQueue,
    spelling: String,
}

/// The GPT-2 byte-to-printable-character bijection: printable ASCII and two
/// Latin-1 ranges map to themselves, everything else is displaced to
/// 0x100 + n in the order encountered.
const fn byte_to_char_table() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    let mut b_idx = 0usize;
    while b_idx < 256 {
        let b = b_idx as u8;
        let keep = (b >= b'!' && b <= b'~') || (b >= 0xa1 && b <= 0xac) || b >= 0xae;
        table[b_idx] = if keep {
            b as char
        } else {
            let c = char::from_u32(0x100 + n).unwrap();
            n += 1;
            c
        };
        b_idx += 1;
    }
    table
}

const fn char_to_byte_table() -> [u16; 512] {
    let mut char_to_byte = [u16::MAX; 512];
    let mut b = 0usize;
    while b < 256 {
        let c = BYTE_TO_CHAR[b] as usize;
        char_to_byte[c] = b as u16;
        b += 1;
    }
    char_to_byte
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_table_is_a_bijection() {
        let table = byte_to_char_table();
        let mut seen = std::collections::HashSet::new();
        for c in table {
            assert!(seen.insert(c), "duplicate mapping for {c:?}");
        }
        // Spot checks against the reference table.
        assert_eq!(table[b'a' as usize], 'a');
        assert_eq!(table[b' ' as usize], '\u{120}'); // 'Ġ'
        assert_eq!(table[b'\n' as usize], '\u{10a}'); // 'Ċ'
    }
}

/// Fixtures and measurements for the file-free tokenizer: the GGUF writer
/// that stands in for a model file, the exact-id encode test, and the load and
/// encode benches. Named `fixture` rather than a bench name because a correctness
/// test lives here too and must not look optional.
#[cfg(test)]
mod fixture {
    use super::*;
    use std::collections::HashMap;
    use std::time::Instant;

    fn str_entry(out: &mut Vec<u8>, value: &str) {
        out.extend_from_slice(&(value.len() as u64).to_le_bytes());
        out.extend_from_slice(value.as_bytes());
    }

    fn kv_string(out: &mut Vec<u8>, key: &str, value: &str) {
        str_entry(out, key);
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        str_entry(out, value);
    }

    fn kv_string_array(out: &mut Vec<u8>, key: &str, values: &[String]) {
        str_entry(out, key);
        out.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        out.extend_from_slice(&8u32.to_le_bytes()); // of STRING
        out.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            str_entry(out, v);
        }
    }

    /// The byte-level alphabet the vocab stores for each raw byte, same mapping
    /// the real loader expects.
    fn single_pieces() -> Vec<String> {
        (0..256)
            .map(|b| {
                let mut buf = [0u8; 4];
                BYTE_TO_CHAR[b].encode_utf8(&mut buf).to_owned()
            })
            .collect()
    }

    /// A metadata-only GGUF whose merge table actually merges: pieces are built
    /// the way BPE builds them, by joining shorter pieces into the words of a
    /// corpus, so encode walks the priority queue instead of emitting one byte per
    /// character. A fixture that never merges measures a different program.
    fn gguf_bytes(vocab: usize) -> Vec<u8> {
        let mut pieces = single_pieces();
        let mut owned: HashMap<String, u32> = pieces.iter().cloned().zip(0..).collect();
        let mut merges: Vec<String> = Vec::new();
        let words: &[&str] = &[
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "then", "writes",
            "code", "and", "reads", "files", "src", "test", "model", "token", "cache", "line",
        ];
        for word in words {
            let chars: Vec<char> = word.chars().collect();
            let mut prefix = chars[0].to_string();
            for &c in &chars[1..] {
                let joined = format!("{prefix}{c}");
                if owned.contains_key(&joined) {
                    prefix = joined;
                    continue;
                }
                owned.insert(joined.clone(), pieces.len() as u32);
                pieces.push(joined.clone());
                merges.push(format!("{prefix} {}", c));
                prefix = joined;
            }
        }
        let letters: Vec<char> = (0..26).map(|i| (b'a' + i) as char).collect();
        let mut filler = 0usize;
        while pieces.len() < vocab {
            let word = format!(
                "{}{}{:x}",
                letters[filler % 26],
                letters[(filler / 26) % 26],
                filler / 676
            );
            if !owned.contains_key(&word) {
                owned.insert(word.clone(), pieces.len() as u32);
                pieces.push(word.clone());
                merges.push(format!("{} {}", letters[filler % 26], &word[1..]));
            }
            filler += 1;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // no tensors
        out.extend_from_slice(&3u64.to_le_bytes()); // three kv pairs
        kv_string(&mut out, "general.architecture", "qwen3");
        kv_string_array(&mut out, "tokenizer.ggml.tokens", &pieces);
        kv_string_array(&mut out, "tokenizer.ggml.merges", &merges);
        out
    }
    /// Server startup pays for the tokenizer once per model, and the merge table
    /// is built from a full copy of the vocabulary map. This measures that build
    /// and one prompt encode, at the vocabulary size a real Qwen or GLM carries.
    ///
    /// ```sh
    /// cargo test -p allpaka-model --lib --locked --release fixture:: --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "CPU cost of tokenizer load and encode"]
    fn tokenizer_load_and_encode() {
        let dir = std::env::temp_dir().join(format!("allpaka-tokbench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for vocab in [40_000usize, 151_936] {
            let path = dir.join(format!("v{vocab}.gguf"));
            std::fs::write(&path, gguf_bytes(vocab)).unwrap();
            let file = allpaka_gguf::GgufFile::open(&path).unwrap();
            let mut open = f64::MAX;
            let mut tokens = f64::MAX;
            let mut rules = f64::MAX;
            for _ in 0..3 {
                let t = Instant::now();
                let f = allpaka_gguf::GgufFile::open(&path).unwrap();
                std::hint::black_box(f.mappings().count());
                open = open.min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                std::hint::black_box(f.vocab_tokens().map(<[String]>::len));
                tokens = tokens.min(t.elapsed().as_secs_f64());
                let t = Instant::now();
                std::hint::black_box(f.merges().map(<[String]>::len));
                rules = rules.min(t.elapsed().as_secs_f64());
            }
            let mut load = f64::MAX;
            let mut tokenizer = None;
            // Nine rounds, alternating with nothing else in the process: the load
            // arm is the noisiest one on a machine that is also compiling.
            for _ in 0..9 {
                let t = Instant::now();
                tokenizer = Some(Tokenizer::from_gguf(&file).unwrap());
                load = load.min(t.elapsed().as_secs_f64());
            }
            let tokenizer = tokenizer.unwrap();
            tokenizer.self_check().unwrap();
            let prose =
                "the quick brown fox jumps over the lazy dog, then writes code. ".repeat(700);
            let mut encode = f64::MAX;
            let mut ids: Vec<u32> = Vec::new();
            for _ in 0..5 {
                let t = Instant::now();
                ids = tokenizer.encode(&prose).unwrap();
                encode = encode.min(t.elapsed().as_secs_f64());
            }
            println!(
                "vocab {vocab}: open {:.1} ms, tokens {:.1} ms, merges {:.1} ms, full load {:.1} ms, encode {} KiB -> {} tokens in {:.2} ms ({:.1} MB/s)",
                open * 1e3,
                tokens * 1e3,
                rules * 1e3,
                load * 1e3,
                prose.len() / 1024,
                ids.len(),
                encode * 1e3,
                prose.len() as f64 / encode / 1e6
            );
            // The fixture names no rule set, so the line above is the default
            // one. These are the ones real models name, on prose and on text
            // that is mostly indentation, digits and punctuation.
            let code = "    if (x[i] >= 1024) {\n\t\treturn fooBar(x, 3.14159);  // ok\n    }\n\n"
                .repeat(700);
            let mut tokenizer = tokenizer;
            for name in [
                "no-such-rule-set",
                "qwen2",
                "llama-bpe",
                "tekken",
                "deepseek-v3",
            ] {
                tokenizer = tokenizer.with_pre_tokenizer(Some(name));
                let mut line = format!("  {name}:");
                for text in [&prose, &code] {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t = Instant::now();
                        std::hint::black_box(tokenizer.encode(text).unwrap());
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    line += &format!(" {:.1} MB/s", text.len() as f64 / best / 1e6);
                }
                println!("{line} (prose, code)");
            }
            // What looking for added tokens costs where there are none to find,
            // and on markup, where every tag opens like one.
            let markup = "<div class=\"a\"><b>the quick</b> <i>brown fox</i></div>\n".repeat(700);
            let added = 100;
            let spelled = |id: usize| match vocab.checked_sub(id + 1) {
                Some(left) if left < added => format!("<|added_{left}|>"),
                _ => tokenizer.pieces[id].clone(),
            };
            let pieces: Vec<String> = (0..vocab).map(spelled).collect();
            let types: Vec<u32> = (0..vocab)
                .map(|id| if id + added < vocab { 1 } else { 4 })
                .collect();
            let plain = Tokenizer::for_testing(&pieces, &[]).unwrap();
            let plain = plain.with_pre_tokenizer(Some("qwen2"));
            let mut line = format!("  qwen2, {added} added tokens, no merges:");
            let mut timed = |tokenizer: &Tokenizer| {
                for text in [&prose, &markup] {
                    let mut best = f64::MAX;
                    for _ in 0..5 {
                        let t = Instant::now();
                        std::hint::black_box(tokenizer.encode(text).unwrap());
                        best = best.min(t.elapsed().as_secs_f64());
                    }
                    line += &format!(" {:.0} us", best * 1e6);
                }
            };
            timed(&plain);
            timed(&plain.with_token_types(&types));
            println!("{line} (prose, markup without the types; with them)");
            std::fs::remove_file(&path).ok();
        }
        std::fs::remove_dir_all(&dir).ok();
    }
    /// A small vocabulary with a known merge list, so the expected ids are exact.
    /// This pins what the position tables and the reused workspace must keep doing:
    /// rank order, longest-match growth, and identical results for one call over two
    /// segments as for two separate calls (which is what buffer reuse could break).
    #[test]
    fn encode_follows_the_merge_table_across_segments() {
        let mut pieces = single_pieces();
        let mut ids: HashMap<String, u32> = pieces.iter().cloned().zip(0..).collect();
        let mut merges: Vec<String> = Vec::new();
        for word in ["the", "then", "cat"] {
            let chars: Vec<char> = word.chars().collect();
            let mut prefix = chars[0].to_string();
            for &c in &chars[1..] {
                let joined = format!("{prefix}{c}");
                if ids.contains_key(&joined) {
                    prefix = joined;
                    continue;
                }
                ids.insert(joined.clone(), pieces.len() as u32);
                pieces.push(joined.clone());
                merges.push(format!("{prefix} {}", c));
                prefix = joined;
            }
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        kv_string(&mut bytes, "general.architecture", "qwen3");
        kv_string_array(&mut bytes, "tokenizer.ggml.tokens", &pieces);
        kv_string_array(&mut bytes, "tokenizer.ggml.merges", &merges);
        let dir = std::env::temp_dir().join(format!("allpaka-encode-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("small.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let file = allpaka_gguf::GgufFile::open(&path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&file).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        let the = ids["the"];
        let then = ids["then"];
        let cat = ids["cat"];
        let space = ids[chr_space()];
        assert_eq!(tokenizer.encode("the").unwrap(), vec![the]);
        // `then` outranks `the` because the whole word is built from lower ranks.
        assert_eq!(tokenizer.encode("then").unwrap(), vec![then]);
        assert_eq!(tokenizer.encode("cat").unwrap(), vec![cat]);
        assert_eq!(tokenizer.encode("the cat").unwrap(), vec![the, space, cat]);
        // The reused workspace must not carry state between segments.
        let twice = tokenizer.encode("the the").unwrap();
        assert_eq!(twice, vec![the, space, the]);
        assert_eq!(
            tokenizer.encode("the the the").unwrap(),
            vec![the, space, the, space, the]
        );
    }

    /// The rule set is the file's to name: the same vocabulary gives other ids
    /// under another `tokenizer.ggml.pre`, and none of this may come from
    /// anywhere but the key.
    #[test]
    fn from_gguf_reads_the_rule_name() {
        let mut pieces = single_pieces();
        let merges: Vec<String> = ["b c", "a b", "ab c", "1 2"].map(String::from).to_vec();
        pieces.extend(["bc", "ab", "abc", "12"].map(String::from));
        let id = |piece: &str| pieces.iter().position(|p| p == piece).unwrap() as u32;
        let dir = std::env::temp_dir().join(format!("allpaka-pre-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let load = |pre: Option<&str>| {
            let mut bytes = Vec::new();
            bytes.extend_from_slice(b"GGUF");
            bytes.extend_from_slice(&3u32.to_le_bytes());
            bytes.extend_from_slice(&0u64.to_le_bytes());
            bytes.extend_from_slice(&(3 + u64::from(pre.is_some())).to_le_bytes());
            kv_string(&mut bytes, "tokenizer.ggml.model", "gpt2");
            if let Some(pre) = pre {
                kv_string(&mut bytes, "tokenizer.ggml.pre", pre);
            }
            kv_string_array(&mut bytes, "tokenizer.ggml.tokens", &pieces);
            kv_string_array(&mut bytes, "tokenizer.ggml.merges", &merges);
            let path = dir.join("pre.gguf");
            std::fs::write(&path, &bytes).unwrap();
            Tokenizer::from_gguf(&allpaka_gguf::GgufFile::open(&path).unwrap()).unwrap()
        };
        let encode = |pre: Option<&str>| load(pre).encode("abc 12").unwrap();
        let space = id(chr_space());
        // Merging takes `b c` first and never arrives at `abc`.
        let merged = [id("a"), id("bc")];
        // Qwen cuts every digit off; Llama 3 keeps up to three together and
        // takes a piece that is in the vocabulary as it stands.
        assert_eq!(
            encode(Some("qwen2")),
            [merged[0], merged[1], space, id("1"), id("2")]
        );
        assert_eq!(encode(Some("llama-bpe")), [id("abc"), space, id("12")]);
        // No key: digits part from their space, and merge.
        assert_eq!(encode(None), [merged[0], merged[1], space, id("12")]);
        // A name nobody knows: whitespace boundaries only.
        assert_eq!(
            encode(Some("no-such-rule-set")),
            [merged[0], merged[1], space, id("12")]
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `<think>` is cut out of the text because the type table says so, and a
    /// fill-in name stays user-defined because the file names the role's token.
    #[test]
    fn from_gguf_reads_the_token_types() {
        let names = [
            "<think>",
            "<|im_start|>",
            "<|fim_prefix|>",
            "<|fim_suffix|>",
        ];
        let mut pieces = single_pieces();
        pieces.extend(names.map(String::from));
        let mut types = vec![1i32; 256];
        types.extend([4, 3, 4, 4]);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&5u64.to_le_bytes());
        kv_string(&mut bytes, "tokenizer.ggml.model", "gpt2");
        kv_string_array(&mut bytes, "tokenizer.ggml.tokens", &pieces);
        str_entry(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        bytes.extend_from_slice(&5u32.to_le_bytes()); // of INT32
        bytes.extend_from_slice(&(types.len() as u64).to_le_bytes());
        bytes.extend(types.iter().flat_map(|kind| kind.to_le_bytes()));
        kv_string_array(&mut bytes, "tokenizer.ggml.merges", &[]);
        str_entry(&mut bytes, "tokenizer.ggml.fim_pre_token_id");
        bytes.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        bytes.extend_from_slice(&258u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("allpaka-types-{}.gguf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let file = allpaka_gguf::GgufFile::open(&path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&file).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(
            tokenizer.encode("<think><|fim_prefix|>").unwrap(),
            [256, 258]
        );
        for text in ["<|im_start|>", "<|fim_suffix|>"] {
            assert_eq!(tokenizer.encode(text).unwrap().len(), text.len(), "{text}");
        }
    }

    fn chr_space() -> &'static str {
        // The byte-level table maps 0x20 to a printable stand-in, not a space.
        let mut buf = [0u8; 4];
        let ch = BYTE_TO_CHAR[32];
        // Leak once per test binary; the value is a single character.
        Box::leak(ch.encode_utf8(&mut buf).to_owned().into_boxed_str())
    }
    /// The inline-completion endpoint (`POST /v1/prompt/predict`, called while
    /// the user types) rebuilds its n-gram pool by tokenizing every message of
    /// the conversation on every request, even though almost nothing changed
    /// between two keystrokes. This measures that rebuild against the same work
    /// served from a memo, and separates the pool build from the draft search.
    #[test]
    #[ignore = "CPU cost of the prompt-predict pool rebuild"]
    fn prompt_predict_pool_rebuild() {
        let mut pieces = single_pieces();
        let mut ids: HashMap<String, u32> = pieces.iter().cloned().zip(0..).collect();
        let mut merges: Vec<String> = Vec::new();
        let words: &[&str] = &[
            "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "writes", "code",
            "reads", "files",
        ];
        for word in words {
            let chars: Vec<char> = word.chars().collect();
            let mut prefix = chars[0].to_string();
            for &c in &chars[1..] {
                let joined = format!("{prefix}{c}");
                if ids.contains_key(&joined) {
                    prefix = joined;
                    continue;
                }
                ids.insert(joined.clone(), pieces.len() as u32);
                pieces.push(joined.clone());
                merges.push(format!("{prefix} {}", c));
                prefix = joined;
            }
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        kv_string_array(&mut bytes, "tokenizer.ggml.tokens", &pieces);
        kv_string_array(&mut bytes, "tokenizer.ggml.merges", &merges);
        let dir = std::env::temp_dir().join(format!("allpaka-predict-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("predict.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let file = allpaka_gguf::GgufFile::open(&path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&file).unwrap();
        std::fs::remove_dir_all(&dir).ok();

        // A conversation as an agent harness would carry it: 60 messages of a few
        // kilobytes each, plus a short draft typed at the end.
        let messages: Vec<String> = (0..60)
            .map(|i| {
                let mut text = String::new();
                for w in 0..200 {
                    text.push_str(words[(i + w) % words.len()]);
                    text.push(' ');
                }
                text
            })
            .collect();
        let total: usize = messages.iter().map(String::len).sum();
        let rebuilt = std::time::Instant::now();
        let mut plain: Vec<u32> = Vec::new();
        for text in &messages {
            plain.extend(tokenizer.encode(text).unwrap());
        }
        let rebuild = rebuilt.elapsed().as_secs_f64();
        let mut memo: HashMap<String, Vec<u32>> = HashMap::new();
        for text in &messages {
            memo.insert(text.clone(), tokenizer.encode(text).unwrap());
        }
        let mut best_memo = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let mut pooled: Vec<u32> = Vec::with_capacity(plain.len());
            for text in &messages {
                if !memo.contains_key(text) {
                    let ids = tokenizer.encode(text).unwrap();
                    memo.insert(text.clone(), ids);
                }
                pooled.extend_from_slice(&memo[text]);
            }
            best_memo = best_memo.min(t.elapsed().as_secs_f64());
            assert_eq!(pooled, plain);
        }
        let last = plain[plain.len() / 2];
        let mut search = f64::MAX;
        for _ in 0..5 {
            let t = std::time::Instant::now();
            let drafts = crate::speculate::find_prompt_drafts(&plain, &plain, last, 12, 2, 4);
            std::hint::black_box(drafts);
            search = search.min(t.elapsed().as_secs_f64());
        }
        println!(
            "conversation {} KiB: pool rebuild {:.2} ms, from memo {:.3} ms ({:.0}x), draft search over {} tokens {:.2} ms",
            total / 1024,
            rebuild * 1e3,
            best_memo * 1e3,
            rebuild / best_memo.max(f64::MIN_POSITIVE),
            plain.len(),
            search * 1e3
        );
    }
}
