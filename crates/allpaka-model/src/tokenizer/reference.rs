//! Token ids recorded from llama.cpp, so that agreement with the reference is
//! checked on every test run and not only when a model file is at hand.
//!
//! Three kinds of evidence. A slice is the part of a real vocabulary that a set
//! of probes can reach: every piece and every merge whose spelling is a
//! substring of a probe, at its real id and in its real order. Merging over a
//! slice takes the same decisions as over the whole vocabulary, so the ids
//! expected here are the ones the model is fed. The rule-name table runs one
//! small made-up vocabulary under every `tokenizer.ggml.pre` value this crate
//! knows, because the two real vocabularies only ever name two of them. The
//! added-token table has an entry of every type, under names the reference
//! retypes and names it leaves alone.
//!
//! Every id comes from `llama-tokenize` of llama.cpp build 13368 (7b923e60a)
//! reading a vocabulary-only GGUF. `tests/tokenizer_parity.rs` takes a list of
//! any length recorded the same way.

use super::Tokenizer;
use std::collections::HashSet;

/// A tokenizer over a slice of a real vocabulary: the listed pieces at their
/// ids, a stand-in that no text spells at every other id.
fn sliced(pieces: &[(u32, &str)], merges: &[&str], pre: &str) -> Tokenizer {
    let size = pieces.iter().map(|&(id, _)| id as usize + 1).max().unwrap();
    let mut table: Vec<String> = (0..size).map(|id| format!("<absent {id}>")).collect();
    for &(id, piece) in pieces {
        table[id as usize] = piece.to_owned();
    }
    let merges: Vec<String> = merges.iter().map(|&rule| rule.to_owned()).collect();
    Tokenizer::for_testing(&table, &merges)
        .unwrap()
        .with_pre_tokenizer(Some(pre))
}

fn assert_ids(tokenizer: &Tokenizer, cases: &[(&str, &[u32])]) {
    for &(text, expected) in cases {
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
    }
}

/// NVIDIA Nemotron 3 Nano 4B, `tokenizer.ggml.pre = pixtral`: runs of spaces,
/// indentation, tabs and line breaks.
#[test]
fn nemotron_ids_match_the_reference() {
    let tokenizer = sliced(NEMOTRON_PIECES, NEMOTRON_MERGES, "pixtral");
    assert_ids(&tokenizer, NEMOTRON_IDS);
}

/// Qwen2.5, `tokenizer.ggml.pre = qwen2`, on the same probes.
#[test]
fn qwen_ids_match_the_reference() {
    let tokenizer = sliced(QWEN_PIECES, QWEN_MERGES, "qwen2");
    assert_ids(&tokenizer, QWEN_IDS);
}

/// The whitespace-only split these vocabularies used to get glued a run of
/// spaces to the word after it; the ids above are out of its reach.
#[test]
fn the_whitespace_fallback_does_not_reproduce_them() {
    let tokenizer = sliced(NEMOTRON_PIECES, NEMOTRON_MERGES, "no-such-rule-set");
    let (text, expected) = NEMOTRON_IDS[0];
    assert_ne!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
}

/// Byte pieces, one entry of every type and spelling that matters, and a few
/// words to merge.
fn vocabulary_with_added_tokens() -> Tokenizer {
    let bytes = Tokenizer::byte_level_pieces();
    let mut pieces = bytes.clone();
    let mut types = vec![1; pieces.len()];
    for &(text, kind) in ADDED {
        pieces.push(text.to_owned());
        types.push(kind);
    }
    let mut merges: Vec<String> = Vec::new();
    for word in ADDED_WORDS {
        for spelled in [format!(" {word}"), word.to_owned()] {
            let mut chain = bytes[spelled.as_bytes()[0] as usize].clone();
            for &byte in &spelled.as_bytes()[1..] {
                let right = &bytes[byte as usize];
                let rule = format!("{chain} {right}");
                if !merges.contains(&rule) {
                    merges.push(rule);
                }
                chain.push_str(right);
                if !pieces.contains(&chain) {
                    pieces.push(chain.clone());
                }
            }
        }
    }
    assert_eq!(pieces.len(), 316);
    Tokenizer::for_testing(&pieces, &merges)
        .unwrap()
        .with_pre_tokenizer(Some("llama-bpe"))
        .with_token_types(&types)
}

/// User-defined tokens come out of plain text whole, longest first, and the
/// text around them is split as if they were not there. Control tokens stay
/// text, as do the names the reference takes for control tokens whatever the
/// file says.
#[test]
fn added_tokens_are_recognised_as_the_reference_does() {
    let tokenizer = vocabulary_with_added_tokens();
    assert_ids(&tokenizer, ADDED_IDS);
    for &(text, ids) in ADDED_IDS {
        assert_eq!(tokenizer.decode(ids), text);
    }
}

const PROBES: [&str; 2] = [
    "  Hello, don't I'LL camelCase;\n/\n x1234567 12",
    "naïve e\u{301}x !\u{301}中文カ \u{ff11}\u{ff12}ｈ\u{ff01}\t\tA",
];

const WORDS: [&str; 10] = [
    "Hello",
    "don",
    "camel",
    "Case",
    "camelCase",
    "naïve",
    "123",
    "1234567",
    "12",
    "中文",
];

/// The vocabulary of the rule-name table: the 256 byte pieces, a merge for
/// every pair of bytes the probes contain, in a scrambled but fixed order, and
/// then [`WORDS`] spelled left to right with and without a space in front.
///
/// The pair merges outrank the word chains, so merging seldom arrives at a
/// whole word, and a rule name under which a whole piece is looked up in the
/// vocabulary first gives ids that no other name gives.
fn made_up_vocabulary() -> (Vec<String>, Vec<String>) {
    let bytes = Tokenizer::byte_level_pieces();
    let mut pieces = bytes.clone();
    let mut known: HashSet<String> = pieces.iter().cloned().collect();
    let mut merges = Vec::new();
    let mut rules = HashSet::new();
    let mut join = |left: &str, right: &str| {
        let rule = format!("{left} {right}");
        if rules.insert(rule.clone()) {
            merges.push(rule);
        }
        let joined = format!("{left}{right}");
        if known.insert(joined.clone()) {
            pieces.push(joined.clone());
        }
        joined
    };
    let mut alphabet = PROBES.concat().into_bytes();
    alphabet.sort_unstable();
    alphabet.dedup();
    let pairs = alphabet.len() * alphabet.len();
    for i in 0..pairs {
        // 7919 is prime and larger than the alphabet: every pair comes up once.
        let pair = i * 7919 % pairs;
        let (left, right) = (pair / alphabet.len(), pair % alphabet.len());
        join(
            &bytes[alphabet[left] as usize],
            &bytes[alphabet[right] as usize],
        );
    }
    for word in WORDS {
        for spelled in [format!(" {word}"), word.to_owned()] {
            let mut chain = bytes[spelled.as_bytes()[0] as usize].clone();
            for &byte in &spelled.as_bytes()[1..] {
                chain = join(&chain, &bytes[byte as usize]);
            }
        }
    }
    (pieces, merges)
}

/// Every name [`super::pretokenizer`] maps, against what llama.cpp does for a
/// GGUF that carries it: the cuts, the digit grouping, and whether a whole
/// piece bypasses merging.
#[test]
fn every_rule_name_cuts_as_the_reference_does() {
    let (pieces, merges) = made_up_vocabulary();
    assert_eq!((pieces.len(), merges.len()), (2916, 2660));
    let mut tokenizer = Tokenizer::for_testing(&pieces, &merges).unwrap();
    let mut seen = HashSet::new();
    for &(names, expected) in RULE_NAMES {
        assert!(
            seen.insert(expected),
            "{names}: indistinguishable from another group"
        );
        for name in names.split(' ') {
            tokenizer = tokenizer.with_pre_tokenizer(Some(name));
            for (probe, ids) in PROBES.iter().zip(expected) {
                assert_eq!(tokenizer.encode(probe).unwrap(), ids, "{name}: {probe:?}");
            }
        }
    }
    // A file without the key is treated as one that says `default`.
    let (names, expected) = RULE_NAMES[0];
    assert_eq!(names, "default");
    tokenizer = tokenizer.with_pre_tokenizer(None);
    for (probe, ids) in PROBES.iter().zip(expected) {
        assert_eq!(tokenizer.encode(probe).unwrap(), ids, "no key: {probe:?}");
    }
}

#[rustfmt::skip]
const RULE_NAMES: &[(&str, [&[u32]; 2])] = &[
    (
        "default",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 39, 116, 1423, 39, 2148, 2867, 1478, 108,
                2057, 560, 59, 10, 47, 10, 1311, 49, 865, 52, 2122, 55, 32, 1313,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 32, 33, 1577, 412, 1866, 273, 1129, 171, 32,
                525, 145, 525, 146, 2117, 136, 525, 129, 9, 9, 65,
            ],
        ],
    ),
    (
        "llama3 llama-v3 llama-bpe falcon3 falcon-h1 midm-2.0 jina-v5-nano lfm2 glm4 \
         glm5",
        [
            &[
                32, 2860, 44, 2865, 1850, 1423, 1536, 76, 2882, 1899, 2613, 1311, 2898, 52,
                2122, 55, 32, 1313,
            ],
            &[
                2895, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525, 145, 525,
                146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "dbrx smaug-bpe chatglm-bpe",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 1536, 76, 2867, 1478, 108,
                2057, 560, 1899, 2613, 1311, 49, 865, 52, 2122, 55, 32, 1313,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "qwen2 deepseek-r1-qwen kormo f2llmv2 domyn-edge megrez stablelm2 hunyuan \
         solar-open grok-2",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 1536, 76, 2867, 1478, 108,
                2057, 560, 1899, 2613, 1311, 49, 50, 51, 52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "qwen35",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 1536, 76, 2867, 1478, 108,
                2057, 560, 1899, 2613, 1311, 49, 50, 51, 52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2892, 790, 101, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "qwen4",
        [
            &[
                32, 2860, 44, 2865, 1850, 1423, 1536, 76, 2882, 1899, 2613, 1311, 49, 50, 51,
                52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2895, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525, 145, 525,
                146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "tekken pixtral nemotron-3.5-embed",
        [
            &[
                32, 2860, 44, 2865, 1850, 1423, 1536, 76, 2870, 2878, 1899, 2613, 1311, 49, 50,
                51, 52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2895, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525, 145, 525,
                146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "tekken-num3",
        [
            &[
                32, 2860, 44, 2865, 1850, 1423, 1536, 76, 2870, 2878, 1899, 2613, 1311, 49, 50,
                417, 53, 1674, 32, 1313,
            ],
            &[
                2895, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525, 145, 525,
                146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "gpt-4o llama4 kanana2 talkie minimax-m2",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 961, 402, 116, 32, 1116, 2148, 2867, 1478, 108,
                2057, 560, 1899, 2613, 1311, 49, 865, 52, 2122, 55, 32, 1313,
            ],
            &[
                2892, 790, 101, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "inkling2",
        [
            &[
                32, 2860, 44, 32, 961, 402, 116, 32, 1116, 2148, 2870, 2878, 1899, 2613, 1311,
                2898, 52, 2122, 55, 32, 1313,
            ],
            &[
                2895, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525, 145, 525,
                146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "gpt-2 phi-2 jina-es jina-de gigachat jina-v2-es jina-v2-de a.x-4.0 mellum \
         modern-bert jina-v1-en jina-v2-code roberta-bpe exaone4 mpt olmo jais \
         trillion granite-docling",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 39, 2148, 2867, 1478, 108,
                2057, 560, 59, 10, 47, 10, 1311, 1313, 417, 53, 1674, 32, 1313,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 347,
                1060, 525, 146, 2117, 136, 525, 129, 9, 9, 65,
            ],
        ],
    ),
    (
        "starcoder refact command-r smollm codeshell exaone minerva-7b mellum2",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 39, 2148, 2867, 1478, 108,
                2057, 560, 59, 10, 47, 10, 1311, 49, 50, 51, 52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 9, 65,
            ],
        ],
    ),
    (
        "deepseek-llm",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 39, 116, 1423, 39, 2148, 2867, 1478, 108,
                2057, 560, 59, 10, 47, 10, 1311, 1313, 417, 53, 1674, 32, 1313,
            ],
            &[
                2465, 2339, 1682, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32,
                525, 145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "deepseek-coder",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 39, 116, 1423, 39, 2148, 2867, 1478, 108,
                2057, 560, 59, 10, 47, 10, 1311, 49, 50, 51, 52, 53, 54, 55, 32, 49, 50,
            ],
            &[
                2892, 790, 101, 1580, 1577, 120, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
    (
        "deepseek-v3 hunyuan-dense joyai-llm hy_v4",
        [
            &[
                32, 2432, 1948, 2083, 44, 32, 2866, 1850, 1423, 1536, 76, 2867, 1478, 108,
                2057, 560, 1899, 2613, 1311, 49, 865, 52, 2122, 55, 32, 1313,
            ],
            &[
                2892, 790, 101, 32, 558, 2535, 952, 1577, 412, 1866, 273, 1129, 171, 32, 525,
                145, 525, 146, 2117, 136, 525, 129, 9, 727,
            ],
        ],
    ),
];

#[rustfmt::skip]
const NEMOTRON_PIECES: &[(u32, &str)] = &[
    (1009, "ĉ"), (1010, "Ċ"), (1032, "Ġ"), (1035, "#"), (1040, "("), (1041, ")"), (1046, "."),
    (1049, "1"), (1058, ":"), (1072, "H"), (1097, "a"), (1098, "b"), (1099, "c"), (1100, "d"),
    (1101, "e"), (1102, "f"), (1105, "i"), (1107, "k"), (1108, "l"), (1110, "n"), (1111, "o"),
    (1114, "r"), (1116, "t"), (1117, "u"), (1120, "x"), (1121, "y"), (1256, "ĠĠ"),
    (1260, "ĠĠĠĠ"), (1262, "en"), (1267, "ĊĊ"), (1272, "Ġc"), (1273, "re"), (1281, "Ġo"),
    (1284, "Ġf"), (1289, "Ġb"), (1293, "ĠĠĠ"), (1298, "nd"), (1299, "el"), (1304, "et"),
    (1328, "ur"), (1344, "Ġre"), (1382, "Ġr"), (1391, "if"), (1404, "Ġy"), (1443, "ĠH"),
    (1458, "ĉĉ"), (1474, "end"), (1522, "ell"), (1558, "de"), (1645, "urn"), (1662, "ok"),
    (1740, "turn"), (1763, "ll"), (1850, "Ġreturn"), (1877, ":Ċ"), (1906, "lo"), (2182, "ĠHe"),
    (2263, "ef"), (2460, "Ġx"), (2569, "Ġ#"), (3004, "return"), (3149, "def"), (3353, "ĉif"),
    (3398, "Ġret"), (3452, "He"), (3640, "):Ċ"), (3739, "ĉreturn"), (4244, "):"),
    (4314, "ret"), (4688, "ĊĊĊ"), (4790, "(x"), (5525, "ello"), (5913, "Ġok"), (8252, "eturn"),
    (10725, "Hel"), (11369, "ĠHel"), (17391, "tu"), (22177, "Hello"), (29027, "ĠHell"),
    (33406, "ĉr"), (36533, "ĉi"), (39098, "etu"), (45383, "ĠHello"), (49172, "ĉret"),
    (53124, "etur"), (59498, "tur"), (62551, "rn"), (109232, "llo"), (117880, "Hell"),
];

#[rustfmt::skip]
const NEMOTRON_MERGES: &[&str] = &[
    "Ġ Ġ", "Ġ ĠĠĠ", "ĠĠ ĠĠ", "ĠĠĠ Ġ", "e n", "Ċ Ċ", "Ġ c", "r e", "Ġ o", "Ġ f", "Ġ b", "Ġ ĠĠ",
    "ĠĠ Ġ", "n d", "e l", "e t", "u r", "Ġ re", "Ġr e", "Ġ r", "i f", "Ġ y", "Ġ H", "ĉ ĉ",
    "e nd", "en d", "e ll", "el l", "d e", "u rn", "ur n", "o k", "t urn", "tu rn", "tur n",
    "l l", "Ġ return", "Ġre turn", "Ġr eturn", "Ġret urn", ": Ċ", "l o", "Ġ He", "ĠH e", "e f",
    "Ġ x", "Ġ #", "r eturn", "re turn", "ret urn", "d ef", "de f", "ĉ if", "ĉi f", "Ġ ret",
    "Ġre t", "Ġr et", "H e", ") :Ċ", "): Ċ", "ĉ return", "ĉr eturn", "ĉret urn", ") :", "r et",
    "re t", "Ċ ĊĊ", "ĊĊ Ċ", "( x", "e llo", "el lo", "ell o", "Ġ ok", "Ġo k", "e turn",
    "et urn", "etu rn", "etur n", "H el", "He l", "Ġ Hel", "ĠH el", "ĠHe l", "t u", "H ello",
    "He llo", "Hel lo", "Hell o", "Ġ Hell", "ĠH ell", "ĠHe ll", "ĠHel l", "ĉ r", "ĉ i", "e tu",
    "et u", "Ġ Hello", "ĠH ello", "ĠHe llo", "ĠHel lo", "ĠHell o", "ĉ ret", "ĉr et", "e tur",
    "et ur", "etu r", "t ur", "tu r", "r n", "l lo", "ll o", "H ell", "He ll", "Hel l",
];

#[rustfmt::skip]
const NEMOTRON_IDS: &[(&str, &[u32])] = &[
    ("  Hello.", &[1032, 45383, 1046]),
    ("):\n    return", &[3640, 1293, 1850]),
    ("a   b  c", &[1097, 1256, 1289, 1032, 1272]),
    ("\tif x:\n\t\treturn 1\n\n\nend ", &[3353, 2460, 1877, 1009, 3739, 1032, 1049, 4688, 1474, 1032]),
    ("def f(x):\n    return x  # ok\n", &[3149, 1284, 4790, 3640, 1293, 1850, 2460, 1032, 2569, 5913, 1010]),
    ("x  \n  y", &[1120, 1256, 1010, 1032, 1404]),
];

#[rustfmt::skip]
const QWEN_PIECES: &[(u32, &str)] = &[
    (2, "#"), (7, "("), (8, ")"), (13, "."), (16, "1"), (25, ":"), (39, "H"), (64, "a"),
    (65, "b"), (66, "c"), (67, "d"), (68, "e"), (69, "f"), (72, "i"), (74, "k"), (75, "l"),
    (77, "n"), (78, "o"), (81, "r"), (83, "t"), (84, "u"), (87, "x"), (88, "y"), (197, "ĉ"),
    (198, "Ċ"), (220, "Ġ"), (256, "ĠĠ"), (257, "ĠĠĠĠ"), (262, "ĠĠĠ"), (265, "re"), (268, "en"),
    (271, "ĊĊ"), (272, "Ġc"), (282, "Ġf"), (293, "Ġb"), (295, "et"), (297, "Ġo"), (298, "ĉĉ"),
    (301, "el"), (303, "nd"), (312, "Ġre"), (324, "ur"), (333, "if"), (379, "Ġy"), (385, "lo"),
    (399, "urn"), (408, "end"), (412, "turn"), (435, "Ġr"), (450, "de"), (470, "Ġreturn"),
    (472, "ĠH"), (510, ":Ċ"), (562, "ok"), (613, "ell"), (654, "ll"), (671, "Ġ#"),
    (689, "return"), (715, "ĠĊ"), (743, "ĉif"), (750, "def"), (823, "ef"), (853, "ĉreturn"),
    (856, "Ġx"), (982, "):Ċ"), (1260, "ĠHe"), (1406, "ĊĊĊ"), (1519, "He"), (1648, "):"),
    (2075, "(x"), (2112, "Ġret"), (2122, "ret"), (2303, "ĠĠĊ"), (2489, "eturn"),
    (4791, "ello"), (5394, "Ġok"), (7000, "ĉr"), (8230, "ĉi"), (9707, "Hello"),
    (11262, "ĉret"), (15806, "ĠHel"), (17200, "ĉre"), (21927, "ĠHello"), (23887, "ĠHell"),
    (24494, "tu"), (31841, "etur"), (32713, "Hel"), (35622, "rn"), (65367, "tur"),
    (80294, "Hell"), (94417, "etu"),
];

#[rustfmt::skip]
const QWEN_MERGES: &[&str] = &[
    "Ġ Ġ", "ĠĠ ĠĠ", "ĠĠ Ġ", "r e", "e n", "Ċ Ċ", "Ġ c", "Ġ f", "Ġ b", "e t", "Ġ o", "ĉ ĉ",
    "e l", "n d", "Ġ re", "u r", "i f", "Ġ y", "l o", "ur n", "en d", "t urn", "Ġ r", "d e",
    "Ġre turn", "Ġ H", ": Ċ", "o k", "el l", "l l", "Ġ #", "re turn", "Ġ Ċ", "ĉ if", "de f",
    "e f", "ĉ return", "Ġ x", ") :Ċ", "ĠH e", "ĊĊ Ċ", "H e", ") :", "( x", "Ġre t", "re t",
    "ĠĠ Ċ", "et urn", "el lo", "Ġo k", "ĉ r", "ĉ i", "H ello", "ĉ ret", "ĠH el", "ĉ re",
    "ĠH ello", "ĠH ell", "t u", "et ur", "H el", "r n", "t ur", "H ell", "et u",
];

#[rustfmt::skip]
const QWEN_IDS: &[(&str, &[u32])] = &[
    ("  Hello.", &[220, 21927, 13]),
    ("):\n    return", &[982, 262, 470]),
    ("a   b  c", &[64, 256, 293, 220, 272]),
    ("\tif x:\n\t\treturn 1\n\n\nend ", &[743, 856, 510, 197, 853, 220, 16, 1406, 408, 220]),
    ("def f(x):\n    return x  # ok\n", &[750, 282, 2075, 982, 262, 470, 856, 220, 671, 5394, 198]),
    ("x  \n  y", &[87, 2303, 220, 379]),
];

#[rustfmt::skip]
const ADDED: &[(&str, u32)] = &[
    ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("<x>", 4), ("ab>", 4), ("bcd", 4),
    ("abcde", 4), ("  ", 4), ("    ", 4), ("\n\n", 4), ("é!", 4),
    ("<\u{ff5c}tool\u{2581}sep\u{ff5c}>", 4), ("eяяя", 4), ("<|im_start|>", 3),
    ("<|im_end|>", 4), ("<|endoftext|>", 4), ("</s>", 4), ("<unk>", 2), ("<old>", 5),
    ("<plain>", 1), ("<|fim_prefix|>", 4), ("<|repo_name|>", 4), ("<|file_sep|>", 4),
    ("<|channel|>", 3), ("<|message|>", 1), ("<|end|>", 3), ("<|return|>", 3), ("<|call|>", 3),
];

const ADDED_WORDS: [&str; 6] = ["hello", "world", "ab", "cd", "12", "the"];

#[rustfmt::skip]
const ADDED_IDS: &[(&str, &[u32])] = &[
    ("<think>\nhello  world</think>\n\nthe <tool_call>{\"a\": 12}</tool_call>", &[
        256, 10, 292, 263, 301, 257, 265, 315, 32, 258, 123, 34, 97, 34, 58, 32, 310, 125, 60,
        47, 116, 111, 111, 108, 95, 99, 97, 108, 108, 62,
    ]),
    (" <think> <x><x>", &[32, 256, 32, 259, 259]),
    ("abcde ab> abcd abcdeяяя <<x>>x>", &[262, 32, 260, 302, 261, 302, 261, 268, 32, 60, 259, 62, 120, 62]),
    ("a     b\n\n\nc", &[97, 264, 32, 98, 265, 10, 99]),
    ("é! <\u{ff5c}tool\u{2581}sep\u{ff5c}>the", &[266, 32, 267, 315]),
    ("<|im_start|>a<|im_end|>b<|endoftext|></s>", &[
        60, 124, 105, 109, 95, 115, 116, 97, 114, 116, 124, 62, 97, 60, 124, 105, 109, 95, 101,
        110, 100, 124, 62, 98, 60, 124, 101, 110, 100, 111, 102, 116, 101, 120, 116, 124, 62,
        60, 47, 115, 62,
    ]),
    ("<unk><old><plain>", &[60, 117, 110, 107, 62, 60, 111, 108, 100, 62, 60, 112, 108, 97, 105, 110, 62]),
    ("<|fim_prefix|>a<|repo_name|>", &[
        60, 124, 102, 105, 109, 95, 112, 114, 101, 102, 105, 120, 124, 62, 97, 60, 124, 114,
        101, 112, 111, 95, 110, 97, 109, 101, 124, 62,
    ]),
    ("<|channel|>a<|message|>b<|end|><|return|>", &[279, 97, 280, 98, 281, 60, 124, 114, 101, 116, 117, 114, 110, 124, 62]),
];
