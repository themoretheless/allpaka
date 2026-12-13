//! A hash builder for tables keyed by engine-internal identifiers.
//!
//! The prefix trie, the merge table and the vocabulary index are keyed by token ids
//! and by piece strings - values the engine produced itself. SipHash earns nothing
//! there and costs a measurable share of tokenizer load and of every encoded
//! prompt, so those tables use a multiply-shift instead. Keys that arrive from
//! outside (a request body, a filename) do not go through here.

use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
pub(crate) struct IdHasher(u64);

impl Hasher for IdHasher {
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    fn write_u8(&mut self, n: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(n)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }

    /// Mixed byte by byte on purpose: the keys are short, and this skips the
    /// length-prefixing the defaulted `write_u32` would add.
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u8(byte);
        }
    }

    fn finish(&self) -> u64 {
        // Spread the high bits so a power-of-two bucket count still sees them.
        self.0 ^ (self.0 >> 32)
    }
}

pub(crate) type IdMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<IdHasher>>;

pub(crate) fn id_map<K, V>(capacity: usize) -> IdMap<K, V> {
    std::collections::HashMap::with_capacity_and_hasher(capacity, BuildHasherDefault::default())
}
