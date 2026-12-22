//! Pre-tokenization: where a text is cut before byte-pair merging starts.
//!
//! Merges never cross a cut, so the cuts decide the ids as much as the merge
//! table does. A GGUF names its rule set in `tokenizer.ggml.pre`; llama.cpp
//! maps that name to a list of regular expressions and applies them one after
//! another, each to the pieces the previous one left. The rule sets here are
//! those expressions written out as scanners over the character classes of
//! [`super::unicode`]: no regex engine runs on the prompt path, and the common
//! rule sets read a text once or twice instead of once per expression.
//!
//! Two properties of the reference are easy to lose and are kept on purpose:
//! a lookahead never sees past the piece being split, and text that no
//! expression matches is not dropped but stays a piece.

use super::unicode::{LETTER, MARK, NONE, NUMBER, PUNCT, SPACE, SYMBOL};
use anyhow::Result;

/// The rule set a vocabulary was trained with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PreTokenizer {
    /// Cut at whitespace boundaries only, the whitespace travelling with the
    /// word after it. No reference tokenizer does this; it is what a
    /// vocabulary with an unrecognised rule name falls back to.
    Whitespace,
    /// No `tokenizer.ggml.pre` in the file: punctuation runs first, then the
    /// GPT-2 rules, then digits apart from their space and in threes.
    Default,
    /// GPT-2: an optional space, then a run of letters, of numbers or of
    /// anything else.
    Gpt2,
    /// Every number character alone, the GPT-2 rules between them.
    DigitsGpt2,
    /// The word-based family: Llama 3, Qwen, Tekken, GPT-4o.
    Words(WordRules),
    /// DeepSeek V2: line breaks, cased-script words, ASCII and full-width
    /// punctuation, trailing space, CJK runs and number runs, in that order.
    DeepSeekLlm,
    /// DeepSeek Coder: line breaks, words, punctuation, CJK runs, single
    /// number characters.
    DeepSeekCoder,
    /// DeepSeek V3, and the Hunyuan and JoyAI names that share its rules:
    /// numbers in threes, Han and kana runs, then words.
    DeepSeekV3,
}

/// What tells the word-based rule sets apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WordRules {
    /// `'s`, `'ll` and the like are pieces of their own.
    contraction_first: bool,
    /// A word takes one such ending along instead.
    contraction_suffix: bool,
    /// A word is capitals followed by lowercase, so `camelCase` is two pieces.
    cased: bool,
    /// Combining marks continue a word.
    marks_in_words: bool,
    /// Combining marks continue a punctuation run.
    marks_in_punct: bool,
    /// How a run of number characters is cut.
    digits: Digits,
    /// A punctuation run takes trailing `/` along with its line breaks.
    slash_tail: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Digits {
    /// Every number character alone.
    Single,
    /// In threes from the left: `1234567` is `123`, `456`, `7`.
    Threes,
    /// In threes from the right, the way thousands are grouped: `1`, `234`,
    /// `567`.
    Thousands,
}

const LLAMA3: WordRules = WordRules {
    contraction_first: true,
    contraction_suffix: false,
    cased: false,
    marks_in_words: false,
    marks_in_punct: true,
    digits: Digits::Threes,
    slash_tail: false,
};
const QWEN2: WordRules = WordRules {
    digits: Digits::Single,
    ..LLAMA3
};
const QWEN35: WordRules = WordRules {
    marks_in_words: true,
    marks_in_punct: false,
    ..QWEN2
};
const TEKKEN: WordRules = WordRules {
    contraction_first: false,
    contraction_suffix: false,
    cased: true,
    marks_in_words: true,
    marks_in_punct: true,
    digits: Digits::Single,
    slash_tail: true,
};
const TEKKEN_THOUSANDS: WordRules = WordRules {
    digits: Digits::Thousands,
    ..TEKKEN
};
const GPT4O: WordRules = WordRules {
    contraction_suffix: true,
    digits: Digits::Threes,
    ..TEKKEN
};

impl PreTokenizer {
    /// The rule set behind a `tokenizer.ggml.pre` value, and whether a piece
    /// that is a vocabulary entry as a whole skips merging (`ignore_merges`
    /// in llama.cpp, which decides both from the same name).
    pub(super) fn from_name(name: Option<&str>) -> (Self, bool) {
        let Some(name) = name else {
            return (Self::Default, false);
        };
        match name {
            "default" => (Self::Default, false),
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
            | "jina-v5-nano" | "lfm2" | "glm4" | "glm5" => (Self::Words(LLAMA3), true),
            "dbrx" | "smaug-bpe" | "chatglm-bpe" => (Self::Words(LLAMA3), false),
            "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "megrez"
            | "stablelm2" | "hunyuan" | "solar-open" | "grok-2" => (Self::Words(QWEN2), false),
            "qwen35" => (Self::Words(QWEN35), false),
            "qwen4" => (Self::Words(QWEN35), true),
            "tekken" | "pixtral" | "nemotron-3.5-embed" => (Self::Words(TEKKEN), true),
            "tekken-num3" => (Self::Words(TEKKEN_THOUSANDS), true),
            "gpt-4o" | "llama4" | "kanana2" | "talkie" | "minimax-m2" => {
                (Self::Words(GPT4O), false)
            }
            "inkling2" => (Self::Words(GPT4O), true),
            "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es"
            | "jina-v2-de" | "a.x-4.0" | "mellum" | "modern-bert" | "jina-v1-en"
            | "jina-v2-code" | "roberta-bpe" | "exaone4" | "mpt" | "olmo" | "jais" | "trillion"
            | "granite-docling" => (Self::Gpt2, false),
            "starcoder" | "refact" | "command-r" | "smollm" | "codeshell" | "exaone"
            | "minerva-7b" | "mellum2" => (Self::DigitsGpt2, false),
            "deepseek-llm" => (Self::DeepSeekLlm, false),
            "deepseek-coder" => (Self::DeepSeekCoder, false),
            "deepseek-v3" | "hunyuan-dense" | "joyai-llm" | "hy_v4" => (Self::DeepSeekV3, false),
            _ => (Self::Whitespace, false),
        }
    }

    /// Calls `emit` with the byte range of every piece of `text`, in order;
    /// the ranges tile the text. `kinds` is [`super::unicode::classify`] of
    /// the same text.
    pub(super) fn split<F>(self, text: &[u8], kinds: &[u8], mut emit: F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        debug_assert_eq!(text.len(), kinds.len());
        let scan = Scan { text, kinds };
        let end = text.len();
        match self {
            Self::Whitespace => scan.whitespace(&mut emit),
            Self::Default => scan.default(&mut emit),
            Self::Gpt2 => scan.gpt2(0, end, &mut emit),
            Self::DigitsGpt2 => scan.digits_gpt2(&mut emit),
            Self::Words(rules) => scan.words(rules, 0, end, &mut emit),
            Self::DeepSeekLlm => scan.deepseek_llm(&mut emit),
            Self::DeepSeekCoder => scan.deepseek_coder(&mut emit),
            Self::DeepSeekV3 => scan.deepseek_v3(&mut emit),
        }
    }
}

/// A text and the class of each of its bytes. Every method takes the range it
/// may look at: `hi` is where the piece being split ends, and nothing at or
/// past it exists as far as the rules are concerned.
struct Scan<'a> {
    text: &'a [u8],
    kinds: &'a [u8],
}

/// Bytes of the UTF-8 character that starts with `lead`.
#[inline]
const fn width(lead: u8) -> usize {
    match lead {
        0..=0xDF => 1 + (lead >= 0xC0) as usize,
        0xE0..=0xEF => 3,
        _ => 4,
    }
}

impl Scan<'_> {
    /// Class of the character at `pos`, [`NONE`] past the end of the piece.
    #[inline]
    fn kind(&self, pos: usize, hi: usize) -> u8 {
        if pos < hi {
            self.kinds[pos]
        } else {
            NONE
        }
    }

    /// End of the run of characters of class `mask` that starts at `pos`.
    #[inline]
    fn take(&self, mut pos: usize, hi: usize, mask: u8) -> usize {
        // A continuation byte is `NONE`, so the bytes of a character that
        // belongs to the run pass without a decode.
        while pos < hi && self.kinds[pos] & (mask | NONE) != 0 {
            pos += 1;
        }
        pos
    }

    /// End of the run of characters of no class in `stop` that starts at `pos`.
    #[inline]
    fn skip(&self, mut pos: usize, hi: usize, stop: u8) -> usize {
        while pos < hi && self.kinds[pos] & stop == 0 {
            pos += 1;
        }
        pos
    }

    /// Length of the contraction at `pos` (`'s 't 'm 'd 're 've 'll`), 0 if
    /// there is none.
    #[inline]
    fn contraction(&self, pos: usize, hi: usize, any_case: bool) -> usize {
        if pos + 1 >= hi || self.text[pos] != b'\'' {
            return 0;
        }
        let fold = |byte: u8| {
            if any_case {
                byte.to_ascii_lowercase()
            } else {
                byte
            }
        };
        let first = fold(self.text[pos + 1]);
        match first {
            b's' | b't' | b'm' | b'd' => 2,
            b'r' | b'v' | b'l' if pos + 2 < hi => {
                let second = if first == b'l' { b'l' } else { b'e' };
                if fold(self.text[pos + 2]) == second {
                    3
                } else {
                    0
                }
            }
            _ => 0,
        }
    }

    /// Where the whitespace run at `pos` is cut: after its last line break if
    /// it has one; otherwise before its last character when a word follows,
    /// so that the word keeps one space of its own; otherwise at its end.
    #[inline]
    fn whitespace_cut(&self, pos: usize, hi: usize, line_breaks: bool) -> usize {
        let (mut end, mut last, mut line_end) = (pos, pos, 0);
        while end < hi && self.kinds[end] & SPACE != 0 {
            last = end;
            let byte = self.text[end];
            end += width(byte);
            if line_breaks && (byte == b'\r' || byte == b'\n') {
                line_end = end;
            }
        }
        if line_end != 0 {
            line_end
        } else if end < hi && last > pos {
            last
        } else {
            end
        }
    }

    /// The fallback: a run of whitespace opens a piece, the word after it
    /// closes it.
    fn whitespace<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let hi = self.text.len();
        let mut pos = 0;
        while pos < hi {
            let word = self.take(pos, hi, SPACE);
            let end = self.skip(word, hi, SPACE);
            emit(pos, end)?;
            pos = end;
        }
        Ok(())
    }

    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`
    fn gpt2<F>(&self, lo: usize, hi: usize, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let mut pos = lo;
        while pos < hi {
            let byte = self.text[pos];
            let contraction = self.contraction(pos, hi, false);
            if contraction != 0 {
                emit(pos, pos + contraction)?;
                pos += contraction;
                continue;
            }
            let start = pos + usize::from(byte == b' ');
            let kind = self.kind(start, hi);
            let end = if kind & LETTER != 0 {
                self.take(start, hi, LETTER)
            } else if kind & NUMBER != 0 {
                self.take(start, hi, NUMBER)
            } else if kind & (SPACE | LETTER | NUMBER | NONE) == 0 {
                self.skip(start, hi, SPACE | LETTER | NUMBER)
            } else {
                self.whitespace_cut(pos, hi, false)
            };
            // Every character falls under one of the four; the guard only
            // keeps a future rule change from standing still.
            let end = if end > pos { end } else { pos + width(byte) };
            emit(pos, end)?;
            pos = end;
        }
        Ok(())
    }

    /// `[\p{P}\$\+<=>\^~\|]`
    #[inline]
    fn default_punct(&self, pos: usize) -> bool {
        let kind = self.kinds[pos];
        kind & PUNCT != 0 || (kind & SYMBOL != 0 && self.text[pos] < 0x80 && self.text[pos] != b'`')
    }

    /// `[\p{P}\$\+<=>\^~\|]+`, then the GPT-2 rules, then `\p{N}+`, then
    /// `[0-9][0-9][0-9]`.
    fn default<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let hi = self.text.len();
        let mut pos = 0;
        while pos < hi {
            let mut end = pos + 1;
            if self.default_punct(pos) {
                while end < hi && (self.kinds[end] == NONE || self.default_punct(end)) {
                    end += 1;
                }
                emit(pos, end)?;
            } else {
                while end < hi && !self.default_punct(end) {
                    end += 1;
                }
                self.gpt2(pos, end, &mut |lo, hi| {
                    // Only a number piece has anything left for the last two
                    // expressions: they part it from its space and cut the
                    // ASCII digits into threes.
                    let digits = lo + usize::from(self.text[lo] == b' ');
                    if self.kind(digits, hi) & NUMBER == 0 {
                        return emit(lo, hi);
                    }
                    if digits > lo {
                        emit(lo, digits)?;
                    }
                    self.digit_triples(digits, hi, emit)
                })?;
            }
            pos = end;
        }
        Ok(())
    }

    /// `[0-9][0-9][0-9]`: what lies between two triples stays one piece.
    fn digit_triples<F>(&self, lo: usize, hi: usize, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let (mut rest, mut pos) = (lo, lo);
        while pos < hi {
            if pos + 3 <= hi && self.text[pos..pos + 3].iter().all(u8::is_ascii_digit) {
                if rest < pos {
                    emit(rest, pos)?;
                }
                emit(pos, pos + 3)?;
                pos += 3;
                rest = pos;
            } else {
                pos += width(self.text[pos]);
            }
        }
        if rest < hi {
            emit(rest, hi)?;
        }
        Ok(())
    }

    /// `\p{N}`, then the GPT-2 rules on what lies between.
    fn digits_gpt2<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let hi = self.text.len();
        let mut pos = 0;
        while pos < hi {
            let end = if self.kinds[pos] & NUMBER != 0 {
                let end = pos + width(self.text[pos]);
                emit(pos, end)?;
                end
            } else {
                let end = self.skip(pos, hi, NUMBER);
                self.gpt2(pos, end, emit)?;
                end
            };
            pos = end;
        }
        Ok(())
    }

    /// The word-based expressions. Llama 3, for one:
    ///
    /// ```text
    /// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
    /// |[^\r\n\p{L}\p{N}]?\p{L}+
    /// |\p{N}{1,3}
    /// | ?[^\s\p{L}\p{N}]+[\r\n]*
    /// |\s*[\r\n]+
    /// |\s+(?!\S)
    /// |\s+
    /// ```
    ///
    /// The others vary the word, the digit grouping and the punctuation tail
    /// as [`WordRules`] says. Tekken and GPT-4o leave digits to a second
    /// expression; nothing else is left over from the first one, so matching
    /// them in place gives the same pieces.
    fn words<F>(&self, rules: WordRules, lo: usize, hi: usize, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let word = if rules.marks_in_words {
            LETTER | MARK
        } else {
            LETTER
        };
        let punct_stop = if rules.marks_in_punct {
            SPACE | LETTER | NUMBER
        } else {
            SPACE | LETTER | NUMBER | MARK
        };
        let mut pos = lo;
        while pos < hi {
            let byte = self.text[pos];
            let kind = self.kinds[pos];
            let after = pos + width(byte);

            if rules.contraction_first {
                let contraction = self.contraction(pos, hi, true);
                if contraction != 0 {
                    emit(pos, pos + contraction)?;
                    pos += contraction;
                    continue;
                }
            }

            // A word, with at most one character of anything but a letter, a
            // number or a line break in front of it.
            let prefixed = byte != b'\r' && byte != b'\n' && kind & (LETTER | NUMBER) == 0;
            if kind & word != 0 || (prefixed && self.kind(after, hi) & word != 0) {
                let end = if rules.cased {
                    self.cased_word(pos, after, hi, prefixed)
                } else if kind & word != 0 {
                    Some(self.take(pos, hi, word))
                } else {
                    Some(self.take(after, hi, word))
                };
                if let Some(mut end) = end {
                    if rules.contraction_suffix {
                        end += self.contraction(end, hi, true);
                    }
                    emit(pos, end)?;
                    pos = end;
                    continue;
                }
            }

            if kind & NUMBER != 0 {
                // The whole run at once, so that counting it for the first
                // group of `Thousands` is not repeated for every group.
                let run = self.take(pos, hi, NUMBER);
                let count = self.kinds[pos..run].iter().filter(|&&k| k != NONE).count();
                let mut group = match rules.digits {
                    Digits::Single => 1,
                    Digits::Threes => 3,
                    Digits::Thousands => (count - 1) % 3 + 1,
                };
                while pos < run {
                    let mut end = pos;
                    for _ in 0..group {
                        if end == run {
                            break;
                        }
                        end += width(self.text[end]);
                    }
                    emit(pos, end)?;
                    pos = end;
                    if rules.digits != Digits::Single {
                        group = 3;
                    }
                }
                continue;
            }

            // Punctuation and everything else that is neither space, letter
            // nor number, with one space in front and the line breaks behind.
            let start = pos + usize::from(byte == b' ');
            if self.kind(start, hi) & (punct_stop | NONE) == 0 {
                let mut end = self.skip(start, hi, punct_stop);
                while end < hi
                    && (matches!(self.text[end], b'\r' | b'\n')
                        || (rules.slash_tail && self.text[end] == b'/'))
                {
                    end += 1;
                }
                emit(pos, end)?;
                pos = end;
                continue;
            }

            let end = if kind & SPACE != 0 {
                self.whitespace_cut(pos, hi, true)
            } else {
                after
            };
            emit(pos, end)?;
            pos = end;
        }
        Ok(())
    }

    /// Code point of the character at `pos`.
    #[inline]
    fn code_point(&self, pos: usize) -> u32 {
        let lead = self.text[pos];
        let tail = |at: usize| u32::from(self.text[pos + at] & 0x3F);
        match width(lead) {
            1 => u32::from(lead),
            2 => u32::from(lead & 0x1F) << 6 | tail(1),
            3 => u32::from(lead & 0x0F) << 12 | tail(1) << 6 | tail(2),
            _ => u32::from(lead & 0x07) << 18 | tail(1) << 12 | tail(2) << 6 | tail(3),
        }
    }

    /// One expression of the shape `\s?[class]{1,longest}` applied to a
    /// piece: every match is a piece, and so is what lies between two matches.
    /// No class holds a whitespace character, so the optional one in front
    /// only counts when the class follows it.
    fn runs<C, F>(
        &self,
        (lo, hi): (usize, usize),
        lead_space: bool,
        longest: usize,
        class: C,
        emit: &mut F,
    ) -> Result<()>
    where
        C: Fn(usize) -> bool,
        F: FnMut(usize, usize) -> Result<()>,
    {
        let (mut rest, mut pos) = (lo, lo);
        while pos < hi {
            let after = pos + width(self.text[pos]);
            let spaced = lead_space && self.kinds[pos] & SPACE != 0 && after < hi;
            let start = if spaced { after } else { pos };
            if !class(start) {
                pos = after;
                continue;
            }
            let (mut end, mut taken) = (start, 0);
            while end < hi && taken < longest && class(end) {
                end += width(self.text[end]);
                taken += 1;
            }
            if rest < pos {
                emit(rest, pos)?;
            }
            emit(pos, end)?;
            (rest, pos) = (end, end);
        }
        if rest < hi {
            emit(rest, hi)?;
        }
        Ok(())
    }

    /// `\s+$`: the whitespace a piece ends with is a piece of its own.
    fn trailing_space<F>(&self, lo: usize, hi: usize, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let mut cut = hi;
        while cut > lo {
            let mut start = cut - 1;
            while self.kinds[start] == NONE {
                start -= 1;
            }
            if self.kinds[start] & SPACE == 0 {
                break;
            }
            cut = start;
        }
        if lo < cut {
            emit(lo, cut)?;
        }
        if cut < hi {
            emit(cut, hi)?;
        }
        Ok(())
    }

    #[inline]
    fn line_break(&self, pos: usize) -> bool {
        matches!(self.text[pos], b'\r' | b'\n')
    }

    /// `[一-龥ࠀ-一가-퟿]`: everything from U+0800 through the common Han
    /// block, and Hangul syllables.
    #[inline]
    fn wide_script(&self, pos: usize) -> bool {
        self.text[pos] >= 0xE0
            && self.kinds[pos] & SPACE == 0
            && matches!(self.code_point(pos), 0x0800..=0x9FA5 | 0xAC00..=0xD7FF)
    }

    /// DeepSeek V2. Each expression splits the pieces of the one before it,
    /// which is observable: the punctuation class spans `:` to `~` and so
    /// holds the ASCII letters, and a word like `naïve` that the second
    /// expression kept whole is cut around its `ï` by the third.
    fn deepseek_llm<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let cased = |pos: usize| {
            let byte = self.text[pos];
            if byte < 0x80 {
                return byte.is_ascii_alphabetic();
            }
            let cp = self.code_point(pos);
            let range = CASED_SCRIPTS.partition_point(|&(first, _)| first <= cp);
            range > 0 && cp <= CASED_SCRIPTS[range - 1].1
        };
        // `[!-/:-~！-／：-～‘-‟　-。]`, less the ideographic space: that
        // one is whitespace to the expression, like every other.
        let punct = |pos: usize| {
            let byte = self.text[pos];
            if byte < 0x80 {
                return matches!(byte, b'!'..=b'/' | b':'..=b'~');
            }
            matches!(
                self.code_point(pos),
                0x2018..=0x201F | 0x3001..=0x3002 | 0xFF01..=0xFF0F | 0xFF1A..=0xFF5E
            )
        };
        let all = (0, self.text.len());
        self.runs(all, false, 1, |pos| self.line_break(pos), &mut |lo, hi| {
            self.runs((lo, hi), true, usize::MAX, cased, &mut |lo, hi| {
                self.runs((lo, hi), true, usize::MAX, punct, &mut |lo, hi| {
                    self.trailing_space(lo, hi, &mut |lo, hi| {
                        let wide = |pos| self.wide_script(pos);
                        self.runs((lo, hi), false, usize::MAX, wide, &mut |lo, hi| {
                            let number = |pos: usize| self.kinds[pos] & NUMBER != 0;
                            self.runs((lo, hi), false, usize::MAX, number, emit)
                        })
                    })
                })
            })
        })
    }

    /// `[\r\n]`, `\s?\p{L}+`, `\s?\p{P}+`, `[一-龥ࠀ-一가-퟿]+`, `\p{N}`.
    fn deepseek_coder<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let of = |mask: u8| move |pos: usize| self.kinds[pos] & mask != 0;
        let all = (0, self.text.len());
        self.runs(all, false, 1, |pos| self.line_break(pos), &mut |lo, hi| {
            self.runs((lo, hi), true, usize::MAX, of(LETTER), &mut |lo, hi| {
                self.runs((lo, hi), true, usize::MAX, of(PUNCT), &mut |lo, hi| {
                    let wide = |pos| self.wide_script(pos);
                    self.runs((lo, hi), false, usize::MAX, wide, &mut |lo, hi| {
                        self.runs((lo, hi), false, 1, of(NUMBER), emit)
                    })
                })
            })
        })
    }

    /// `\p{N}{1,3}`, `[一-龥぀-ゟ゠-ヿ]+`, then the words of
    /// [`Self::deepseek_words`].
    fn deepseek_v3<F>(&self, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let number = |pos: usize| self.kinds[pos] & NUMBER != 0;
        let han_or_kana = |pos: usize| {
            matches!(self.text[pos], 0xE3..=0xE9)
                && matches!(self.code_point(pos), 0x3040..=0x30FF | 0x4E00..=0x9FA5)
        };
        let all = (0, self.text.len());
        self.runs(all, false, 3, number, &mut |lo, hi| {
            self.runs((lo, hi), false, usize::MAX, han_or_kana, &mut |lo, hi| {
                self.deepseek_words(lo, hi, emit)
            })
        })
    }

    /// The last expression of DeepSeek V3:
    ///
    /// ```text
    /// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    /// |[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    /// | ?[\p{P}\p{S}]+[\r\n]*
    /// |\s*[\r\n]+
    /// |\s+(?!\S)
    /// |\s+
    /// ```
    ///
    /// Unlike the word-based family it leaves characters unmatched (a control
    /// character before punctuation, a number piece from the first
    /// expression), and a stretch of those stays one piece.
    fn deepseek_words<F>(&self, lo: usize, hi: usize, emit: &mut F) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let word = LETTER | MARK;
        let (mut rest, mut pos) = (lo, lo);
        while pos < hi {
            let byte = self.text[pos];
            let kind = self.kinds[pos];
            let after = pos + width(byte);
            let start = pos + usize::from(byte == b' ');
            let end = if byte.is_ascii_punctuation()
                && after < hi
                && self.text[after].is_ascii_alphabetic()
            {
                let mut end = after;
                while end < hi && self.text[end].is_ascii_alphabetic() {
                    end += 1;
                }
                end
            } else if kind & word != 0 {
                self.take(pos, hi, word)
            } else if !self.line_break(pos)
                && kind & (LETTER | PUNCT | SYMBOL) == 0
                && self.kind(after, hi) & word != 0
            {
                self.take(after, hi, word)
            } else if self.kind(start, hi) & (PUNCT | SYMBOL) != 0 {
                let mut end = self.take(start, hi, PUNCT | SYMBOL);
                while end < hi && self.line_break(end) {
                    end += 1;
                }
                end
            } else if kind & SPACE != 0 {
                self.whitespace_cut(pos, hi, true)
            } else {
                pos = after;
                continue;
            };
            if rest < pos {
                emit(rest, pos)?;
            }
            emit(pos, end)?;
            (rest, pos) = (end, end);
        }
        if rest < hi {
            emit(rest, hi)?;
        }
        Ok(())
    }

    /// End of the cased word at `pos`, whose first character ends at `after`:
    ///
    /// ```text
    /// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+
    /// |[^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*
    /// ```
    ///
    /// The alternatives are tried in the order a backtracking matcher tries
    /// them, which is what decides the cut when a mark could be either the
    /// character in front or part of the word.
    #[inline]
    fn cased_word(&self, pos: usize, after: usize, hi: usize, prefixed: bool) -> Option<usize> {
        let capitals_then_lowercase = |from: usize| {
            let (capitals, caseless_end) = self.capitals(from, hi);
            if capitals < hi && self.text[capitals].is_ascii_lowercase() {
                Some(self.lowercase(capitals, hi))
            } else {
                // The lowercase part cannot be empty: give capitals back until
                // it finds a character that is neither case, which only a
                // non-ASCII one is.
                caseless_end
            }
        };
        let capitals_first = |from: usize| {
            let (capitals, _) = self.capitals(from, hi);
            (capitals > from).then(|| self.lowercase(capitals, hi))
        };
        prefixed
            .then(|| capitals_then_lowercase(after))
            .flatten()
            .or_else(|| capitals_then_lowercase(pos))
            .or_else(|| prefixed.then(|| capitals_first(after)).flatten())
            .or_else(|| capitals_first(pos))
    }

    /// End of the run of letters and marks other than `a-z` at `pos`, and the
    /// end of the last non-ASCII character in it.
    #[inline]
    fn capitals(&self, mut pos: usize, hi: usize) -> (usize, Option<usize>) {
        let mut caseless_end = None;
        while pos < hi {
            let byte = self.text[pos];
            if self.kinds[pos] & (LETTER | MARK) == 0 || byte.is_ascii_lowercase() {
                break;
            }
            pos += width(byte);
            if byte >= 0x80 {
                caseless_end = Some(pos);
            }
        }
        (pos, caseless_end)
    }

    /// End of the run of letters and marks other than `A-Z` at `pos`.
    #[inline]
    fn lowercase(&self, mut pos: usize, hi: usize) -> usize {
        while pos < hi {
            let byte = self.text[pos];
            if self.kinds[pos] & (LETTER | MARK) == 0 || byte.is_ascii_uppercase() {
                break;
            }
            pos += width(byte);
        }
        pos
    }
}

/// The letters of the second DeepSeek V2 expression past ASCII, as inclusive
/// code point ranges: the scripts that have case, Latin through Adlam.
#[rustfmt::skip]
static CASED_SCRIPTS: [(u32, u32); 82] = [
    (0x00b5, 0x00b5), (0x00c0, 0x00d6), (0x00d8, 0x00f6), (0x00f8, 0x01ba), (0x01bc, 0x01bf),
    (0x01c4, 0x0293), (0x0295, 0x02af), (0x0370, 0x0373), (0x0376, 0x0377), (0x037b, 0x037d),
    (0x037f, 0x037f), (0x0386, 0x0386), (0x0388, 0x038a), (0x038c, 0x038c), (0x038e, 0x03a1),
    (0x03a3, 0x03f5), (0x03f7, 0x0481), (0x048a, 0x052f), (0x0531, 0x0556), (0x10a0, 0x10c5),
    (0x13a0, 0x13f5), (0x13f8, 0x13fd), (0x1c90, 0x1cba), (0x1cbd, 0x1cbf), (0x1d00, 0x1d2b),
    (0x1d6b, 0x1d77), (0x1d79, 0x1d9a), (0x1e00, 0x1f15), (0x1f18, 0x1f1d), (0x1f20, 0x1f45),
    (0x1f48, 0x1f4d), (0x1f50, 0x1f57), (0x1f59, 0x1f59), (0x1f5b, 0x1f5b), (0x1f5d, 0x1f5d),
    (0x1f5f, 0x1f7d), (0x1f80, 0x1fb4), (0x1fb6, 0x1fbc), (0x1fbe, 0x1fbe), (0x1fc2, 0x1fc4),
    (0x1fc6, 0x1fcc), (0x1fd0, 0x1fd3), (0x1fd6, 0x1fdb), (0x1fe0, 0x1fec), (0x1ff2, 0x1ff4),
    (0x1ff6, 0x1ffc), (0x2102, 0x2102), (0x2107, 0x2107), (0x210a, 0x2113), (0x2115, 0x2115),
    (0x2119, 0x211d), (0x2124, 0x2124), (0x2126, 0x2126), (0x2128, 0x2128), (0x212a, 0x212d),
    (0x212f, 0x2134), (0x2139, 0x2139), (0x213c, 0x213f), (0x2145, 0x2149), (0x214e, 0x214e),
    (0x2183, 0x2184), (0x2c00, 0x2c7b), (0x2c7e, 0x2ce4), (0x2ceb, 0x2cee), (0x2cf2, 0x2cf3),
    (0xa640, 0xa66d), (0xa680, 0xa69b), (0xa722, 0xa76f), (0xa771, 0xa787), (0xa78b, 0xa78e),
    (0xab70, 0xabbf), (0xfb00, 0xfb06), (0xfb13, 0xfb17), (0xff21, 0xff3a), (0xff41, 0xff5a),
    (0x10400, 0x1044f), (0x104b0, 0x104d3), (0x104d8, 0x104fb), (0x10c80, 0x10cb2), (0x10cc0, 0x10cf2),
    (0x118a0, 0x118df), (0x1e900, 0x1e943),
];

#[cfg(test)]
mod tests {
    use super::super::unicode::classify;
    use super::*;

    fn pieces<'a>(name: Option<&str>, text: &'a str) -> Vec<&'a str> {
        let mut kinds = Vec::new();
        classify(text, &mut kinds);
        let mut out = Vec::new();
        PreTokenizer::from_name(name)
            .0
            .split(text.as_bytes(), &kinds, |lo, hi| {
                out.push(&text[lo..hi]);
                Ok(())
            })
            .unwrap();
        assert_eq!(out.concat(), text, "the pieces must tile the text");
        out
    }

    #[test]
    fn a_run_of_spaces_leaves_one_space_to_the_word_after_it() {
        for name in [
            "llama-bpe",
            "qwen2",
            "qwen35",
            "tekken",
            "pixtral",
            "gpt-4o",
        ] {
            let name = Some(name);
            assert_eq!(pieces(name, "  Hello."), [" ", " Hello", "."]);
            assert_eq!(pieces(name, "a   b"), ["a", "  ", " b"]);
            assert_eq!(pieces(name, "a   "), ["a", "   "]);
            assert_eq!(pieces(name, "a\t\tb"), ["a", "\t", "\tb"]);
            assert_eq!(
                pieces(name, "a\u{a0}\u{3000}b"),
                ["a", "\u{a0}", "\u{3000}b"]
            );
        }
        for name in [Some("gpt-2"), Some("default"), None] {
            assert_eq!(pieces(name, "  Hello."), [" ", " Hello", "."]);
            assert_eq!(pieces(name, "a   b"), ["a", "  ", " b"]);
            assert_eq!(pieces(name, "a\t\tb"), ["a", "\t", "\t", "b"]);
        }
    }

    #[test]
    fn indentation_is_cut_after_the_line_break() {
        for name in ["llama-bpe", "qwen2", "qwen35", "tekken", "gpt-4o"] {
            assert_eq!(
                pieces(Some(name), "f(x):\n    return x\n\n\n  y"),
                ["f", "(x", "):\n", "   ", " return", " x", "\n\n\n", " ", " y"]
            );
            assert_eq!(pieces(Some(name), "a \n \n b"), ["a", " \n \n", " b"]);
            assert_eq!(pieces(Some(name), "a\r\n\tb"), ["a", "\r\n", "\tb"]);
        }
        assert_eq!(
            pieces(Some("gpt-2"), "f(x):\n    return x"),
            ["f", "(", "x", "):", "\n   ", " return", " x"]
        );
    }

    #[test]
    fn digits_are_grouped_as_the_rule_set_says() {
        assert_eq!(
            pieces(Some("llama-bpe"), "12345 67"),
            ["123", "45", " ", "67"]
        );
        assert_eq!(pieces(Some("gpt-4o"), "12345 67"), ["123", "45", " ", "67"]);
        assert_eq!(pieces(Some("qwen2"), "123 4"), ["1", "2", "3", " ", "4"]);
        assert_eq!(pieces(Some("tekken"), "123 4"), ["1", "2", "3", " ", "4"]);
        assert_eq!(
            pieces(Some("tekken-num3"), "1234567 89"),
            ["1", "234", "567", " ", "89"]
        );
        assert_eq!(pieces(Some("gpt-2"), "12345 67"), ["12345", " 67"]);
        assert_eq!(pieces(Some("smollm"), "a12 3"), ["a", "1", "2", " ", "3"]);
        assert_eq!(pieces(None, "1234567 89"), ["123", "456", "7", " ", "89"]);
        assert_eq!(pieces(None, "12٣456"), ["12٣", "456"]);
    }

    #[test]
    fn contractions_follow_the_rule_set() {
        assert_eq!(
            pieces(Some("llama-bpe"), "don't I'LL we'Re"),
            ["don", "'t", " I", "'LL", " we", "'Re"]
        );
        assert_eq!(
            pieces(Some("gpt-2"), "don't I'LL"),
            ["don", "'t", " I", "'", "LL"]
        );
        // Tekken has no contraction rule; GPT-4o keeps the ending on the word.
        assert_eq!(pieces(Some("tekken"), "don't"), ["don", "'t"]);
        assert_eq!(pieces(Some("gpt-4o"), "don't it's"), ["don't", " it's"]);
        // With no rule name the apostrophe is punctuation before anything else.
        assert_eq!(pieces(None, "don't"), ["don", "'", "t"]);
    }

    #[test]
    fn cased_rule_sets_cut_where_the_case_turns() {
        for name in ["tekken", "gpt-4o"] {
            assert_eq!(
                pieces(Some(name), "camelCase HTTPServer XMLHttp ABC"),
                ["camel", "Case", " HTTPServer", " XMLHttp", " ABC"]
            );
            // Cyrillic has case, but the rule only knows the ASCII one.
            assert_eq!(pieces(Some(name), "приветМир"), ["приветМир"]);
            assert_eq!(pieces(Some(name), "ÉA b"), ["É", "A", " b"]);
        }
        assert_eq!(pieces(Some("llama-bpe"), "camelCase"), ["camelCase"]);
    }

    #[test]
    fn marks_go_where_the_rule_set_puts_them() {
        let text = "e\u{301}x !\u{301}\u{301}";
        assert_eq!(
            pieces(Some("llama-bpe"), text),
            ["e", "\u{301}x", " !\u{301}\u{301}"]
        );
        assert_eq!(
            pieces(Some("qwen35"), text),
            ["e\u{301}x", " !", "\u{301}\u{301}"]
        );
        assert_eq!(
            pieces(Some("tekken"), text),
            ["e\u{301}x", " !\u{301}\u{301}"]
        );
    }

    #[test]
    fn punctuation_takes_its_line_breaks_along() {
        assert_eq!(
            pieces(Some("qwen2"), "a;\n\n/\n x"),
            ["a", ";\n\n", "/\n", " x"]
        );
        assert_eq!(
            pieces(Some("tekken"), "a;\n\n/\n x"),
            ["a", ";\n\n/\n", " x"]
        );
        assert_eq!(pieces(None, "a, b... c"), ["a", ",", " b", "...", " c"]);
        assert_eq!(pieces(None, "x  ,"), ["x", "  ", ","]);
    }

    #[test]
    fn an_unknown_name_keeps_the_whitespace_split() {
        let name = Some("not-a-rule-set");
        assert_eq!(pieces(name, "a b  c"), ["a", " b", "  c"]);
        assert_eq!(pieces(name, "  lead"), ["  lead"]);
        assert_eq!(pieces(name, "tail "), ["tail", " "]);
        assert_eq!(pieces(name, "a,b\u{3000}c"), ["a,b", "\u{3000}c"]);
    }
}
