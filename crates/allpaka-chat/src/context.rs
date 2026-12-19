use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Root {
    pub alias: String,
    pub path: PathBuf,
    #[serde(default)]
    pub writable: bool,
    #[serde(default)]
    pub repository: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ssh: Option<crate::ssh::SshTarget>,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Project {
    pub id: String,
    pub name: String,
    pub roots: Vec<Root>,
    #[serde(default)]
    pub instructions: String,
}
impl Project {
    pub fn validate(&mut self, history: &Path) -> Result<()> {
        if self.name.trim().is_empty()
            || self.name.len() > 100
            || self.roots.is_empty()
            || self.roots.len() > 20
            || self.instructions.len() > 16000
        {
            bail!("Project needs a name and 1–20 context folders");
        }
        let mut aliases = std::collections::HashSet::new();
        for r in &mut self.roots {
            if r.alias.is_empty()
                || r.alias.len() > 40
                || !r
                    .alias
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
                || !aliases.insert(r.alias.clone())
            {
                bail!("Context aliases must be unique letters, digits, - or _");
            }
            if let Some(target) = &r.ssh {
                crate::ssh::validate_target(target)?;
                crate::ssh::validate_remote_root(&r.path)?;
            } else {
                r.path = r
                    .path
                    .canonicalize()
                    .with_context(|| format!("Folder unavailable: {}", r.path.display()))?;
                if !r.path.is_dir() {
                    bail!("Context must be a folder or local repository");
                }
                if r.path == history || r.path.starts_with(history) {
                    bail!("Conversation storage cannot be a context root");
                }
                r.repository = r.path.join(".git").exists();
            }
        }
        Ok(())
    }
    pub fn root<'a>(&'a self, path: &str, write: bool) -> Result<(&'a Path, String)> {
        let (alias, relative) = path.split_once('/').unwrap_or((path, "."));
        let root = self
            .roots
            .iter()
            .find(|r| r.alias == alias)
            .context("Use context-alias/relative-path; list context roots with path '.'")?;
        if write && !root.writable {
            bail!("This context folder is read-only");
        }
        Ok((&root.path, relative.into()))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Image {
    pub name: String,
    pub mime: String,
    pub data: String,
}

/// One byte per possible value: the base64 alphabet `A-Z a-z 0-9 + / =`.
/// `=` is allowed anywhere, which is what validation has always accepted.
const BASE64_BYTE: [bool; 256] = {
    let mut table = [false; 256];
    let mut byte = 0;
    while byte < 256 {
        table[byte] = (byte >= b'A' as usize && byte <= b'Z' as usize)
            || (byte >= b'a' as usize && byte <= b'z' as usize)
            || (byte >= b'0' as usize && byte <= b'9' as usize)
            || byte == b'+' as usize
            || byte == b'/' as usize
            || byte == b'=' as usize;
        byte += 1;
    }
    table
};

/// Whether every byte belongs to the base64 alphabet.
///
/// This is the byte pass of [`validate_images`], which a step repeats for the
/// whole history: NEON folds 16 bytes per iteration where the scalar range
/// checks ran at about 1 GB/s.
#[inline]
fn base64_payload(data: &[u8]) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64, and the helper only reads the
        // 16-byte blocks that fit inside `data` plus its scalar tail.
        unsafe { base64_payload_neon(data) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        data.iter().all(|&b| BASE64_BYTE[b as usize])
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn base64_payload_neon(data: &[u8]) -> bool {
    use std::arch::aarch64::*;
    let mut seen = vdupq_n_u8(0xFF);
    let mut offset = 0;
    while offset + 16 <= data.len() {
        // SAFETY: `offset + 16 <= data.len()`, so the load stays in bounds.
        let block = unsafe { vld1q_u8(data.as_ptr().add(offset)) };
        let upper = vandq_u8(
            vcgeq_u8(block, vdupq_n_u8(b'A')),
            vcleq_u8(block, vdupq_n_u8(b'Z')),
        );
        let lower = vandq_u8(
            vcgeq_u8(block, vdupq_n_u8(b'a')),
            vcleq_u8(block, vdupq_n_u8(b'z')),
        );
        let digit = vandq_u8(
            vcgeq_u8(block, vdupq_n_u8(b'0')),
            vcleq_u8(block, vdupq_n_u8(b'9')),
        );
        let punctuation = vorrq_u8(
            vorrq_u8(
                vceqq_u8(block, vdupq_n_u8(b'+')),
                vceqq_u8(block, vdupq_n_u8(b'/')),
            ),
            vceqq_u8(block, vdupq_n_u8(b'=')),
        );
        let valid = vorrq_u8(vorrq_u8(upper, lower), vorrq_u8(digit, punctuation));
        seen = vandq_u8(seen, valid);
        offset += 16;
    }
    // The reduction and the trailing bytes are the cheap part; `seen` already
    // proves the blocks handled above.
    vminvq_u8(seen) != 0 && data[offset..].iter().all(|&b| BASE64_BYTE[b as usize])
}

pub fn validate_images(images: &[Image], provider: &str) -> Result<()> {
    if images.len() > 4 {
        bail!("Up to 4 images per message");
    }
    if provider == "deepseek" && !images.is_empty() {
        bail!("This DeepSeek connection is text-only; choose a vision model with another provider");
    }
    let mut size = 0;
    for i in images {
        if !["image/png", "image/jpeg", "image/webp", "image/gif"].contains(&i.mime.as_str())
            || i.name.len() > 250
            || i.data.is_empty()
            || i.data.len() % 4 != 0
            || !base64_payload(i.data.as_bytes())
        {
            bail!("Invalid image attachment");
        }
        size += i.data.len();
    }
    if size > 8_000_000 {
        bail!("Images exceed 6 MB total before base64 encoding");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What image validation costs now that the byte pass is NEON: the scalar
    /// range checks ran at about 1 GB/s (460–480 µs per 480 KB image, 110–116 ms
    /// for 20 steps of 12 images); `base64_payload` checks 16 bytes per
    /// iteration and the same set takes about 5.5 ms. What remains is the
    /// repetition: the step loop validates every attachment of the whole history
    /// on every step (`runtime/turn.rs:171`). Skipping repeats is not safe yet:
    /// an attachment can be put onto a message that already sits in history
    /// (`runtime/actor.rs:179`), so any cache of "validated" needs an
    /// invalidation signal that survives that assignment.
    ///
    /// ```sh
    /// cargo test -p allpaka-chat --lib --locked --release context -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "CPU A/B for per-step image validation"]
    fn image_validation_stage() {
        let images: Vec<Image> = (0..12)
            .map(|i| Image {
                name: format!("screenshot-{i}.png"),
                mime: "image/png".into(),
                data: base64ish(480_000, i),
            })
            .collect();
        let mut best = f64::MAX;
        for _ in 0..7 {
            let t = std::time::Instant::now();
            for _ in 0..20 {
                for image in &images {
                    validate_images(std::slice::from_ref(image), "openai").unwrap();
                }
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "12 images x 480 KB, 20 steps: {:.1} ms per step-set, {:.1} us per image",
            best * 1e3,
            best * 1e6 / (12 * 20) as f64
        );
    }

    /// Base64-shaped payload: the alphabet the check accepts, with the same byte
    /// distribution a real encoded image has.
    fn base64ish(len: usize, salt: usize) -> String {
        const ALPHA: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(len);
        let mut x = 0x2545_f491_4f6c_dd1dusize ^ salt;
        let mut buf: Vec<u8> = Vec::with_capacity(len);
        for _ in 0..len {
            x ^= x >> 33;
            x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
            x ^= x >> 33;
            let at = (x >> 11) % ALPHA.len();
            buf.push(ALPHA[at]);
        }
        out.push_str(std::str::from_utf8(&buf).unwrap());
        out
    }
    #[test]
    fn root_permissions_are_independent() {
        let p = Project {
            id: "test".into(),
            name: "test".into(),
            instructions: String::new(),
            roots: vec![
                Root {
                    alias: "source".into(),
                    path: PathBuf::from("/tmp/source"),
                    writable: true,
                    repository: true,
                    ssh: None,
                },
                Root {
                    alias: "reference".into(),
                    path: PathBuf::from("/tmp/reference"),
                    writable: false,
                    repository: false,
                    ssh: None,
                },
            ],
        };
        assert!(p.root("source/a", true).is_ok());
        assert!(p.root("reference/a", false).is_ok());
        assert!(p.root("reference/a", true).is_err());
        assert!(p.root("other/a", false).is_err());
    }
    #[test]
    fn text_provider_rejects_image_context() {
        let image = Image {
            name: "x.png".into(),
            mime: "image/png".into(),
            data: "aGVsbG8=".into(),
        };
        assert!(validate_images(std::slice::from_ref(&image), "deepseek").is_err());
        assert!(validate_images(&[image], "anthropic").is_ok());
    }

    #[test]
    fn the_base64_byte_pass_matches_the_reference_alphabet() {
        let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=";
        for byte in 0..=255u8 {
            assert_eq!(
                base64_payload(&[byte]),
                alphabet.contains(&byte),
                "byte {byte}"
            );
        }
        for len in 0..=40 {
            let data = vec![b'A'; len];
            assert!(base64_payload(&data), "len {len}");
            if len > 0 {
                let mut low = data.clone();
                low[len - 1] = b'-';
                assert!(!base64_payload(&low), "invalid low tail, len {len}");
                let mut high = data.clone();
                high[len - 1] = 0x80;
                assert!(!base64_payload(&high), "invalid high tail, len {len}");
            }
        }
        // Every position inside the NEON blocks as well as the scalar tail.
        let valid = vec![b'Z'; 64];
        for at in 0..valid.len() {
            let mut bad = valid.clone();
            bad[at] = b'-';
            assert!(!base64_payload(&bad), "invalid byte at {at}");
        }
    }
}
