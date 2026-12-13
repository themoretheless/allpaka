//! Read-only inventory for the manager. No writes or network access. Individual
//! file failures cannot hide the other models in a library.
use crate::{local_file_key, split_paths};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

pub struct Local {
    pub file_key: String,
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub parts: usize,
    pub source: &'static str,
}

#[derive(Default)]
pub struct Inventory {
    pub models: BTreeMap<String, Local>,
    pub skipped: usize,
}

const MAX_ENTRIES: usize = 100_000;

/// Pass the canonical manager root when its own publication manifests have
/// already been validated. Other libraries are always read as plain files.
pub fn scan(roots: &[PathBuf], managed: Option<&Path>) -> Inventory {
    let mut inventory = Inventory::default();
    let mut remaining = MAX_ENTRIES;
    let mut seen = std::collections::HashSet::new();
    for root in roots {
        let Ok(root) = root.canonicalize() else {
            continue;
        };
        if !seen.insert(root.clone()) {
            continue;
        }
        if ["manifests", "blobs"].iter().all(|folder| {
            root.join(folder)
                .symlink_metadata()
                .is_ok_and(|m| m.is_dir())
        }) {
            inventory.walk(
                &root,
                &root.join("manifests"),
                true,
                0,
                &mut remaining,
                managed,
            );
        }
        inventory.walk(&root, &root, false, 0, &mut remaining, managed);
    }
    inventory
}

fn is_first(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some((prefix, count)) = stem.rsplit_once("-of-") else {
        return true;
    };
    let Some((_, index)) = prefix.rsplit_once('-') else {
        return true;
    };
    count.len() != 5
        || index.len() != 5
        || !count
            .bytes()
            .chain(index.bytes())
            .all(|x| x.is_ascii_digit())
        || index == "00001"
}

impl Inventory {
    fn walk(
        &mut self,
        root: &Path,
        dir: &Path,
        ollama: bool,
        depth: u8,
        remaining: &mut usize,
        managed: Option<&Path>,
    ) {
        if depth > 8 || *remaining == 0 {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            if *remaining == 0 {
                self.skipped += 1;
                break;
            }
            *remaining -= 1;
            let Ok(name) = e.file_name().into_string() else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let path = e.path();
            let Ok(ty) = e.file_type() else { continue };
            if ty.is_dir() {
                if !ollama
                    && (matches!(name.as_str(), "blobs" | "manifests" | "refs")
                        || (managed == Some(dir)
                            && name.starts_with("gguf-")
                            && name.len() == 29
                            && path.join("allpaka.json").is_file()))
                {
                    continue;
                }
                self.walk(root, &path, ollama, depth + 1, remaining, managed);
                continue;
            }
            if ollama {
                if ty.is_file() && self.ollama(root, &path).is_none() {
                    self.skipped += 1;
                }
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if !lower.ends_with(".gguf")
                || lower.contains("mmproj")
                || !is_first(&path)
                || !(ty.is_file() || ty.is_symlink())
            {
                continue;
            }
            // Only HF snapshot symlinks to a blob in this root are accepted.
            let hf = path
                .components()
                .any(|part| part.as_os_str() == "snapshots");
            let source = if hf {
                "Hugging Face"
            } else if path
                .components()
                .any(|part| part.as_os_str() == "modelscope")
            {
                "ModelScope"
            } else {
                "GGUF"
            };
            let title = name[..name.len() - 5].to_owned();
            if self.add(root, &path, title, source, None, hf).is_none() {
                self.skipped += 1;
            }
        }
    }

    fn add(
        &mut self,
        root: &Path,
        path: &Path,
        name: String,
        source: &'static str,
        expected: Option<u64>,
        hf: bool,
    ) -> Option<()> {
        let parts = split_paths(path).ok()?;
        let mut bytes = 0u64;
        for part in &parts {
            let target = part.canonicalize().ok()?;
            if !target.starts_with(root) || !target.is_file() {
                return None;
            }
            if part.is_symlink() && !(hf && target.parent()?.file_name()? == "blobs") {
                return None;
            }
            let mut file = File::open(&target).ok()?;
            let size = file.metadata().ok()?.len();
            let mut magic = [0; 4];
            file.read_exact(&mut magic).ok()?;
            if &magic != b"GGUF" || size < 24 {
                return None;
            }
            bytes = bytes.checked_add(size)?;
        }
        if expected.is_some_and(|n| n != bytes) {
            return None;
        }
        let file_key = local_file_key(path).ok()?;
        self.models
            .entry(file_key.clone())
            .or_insert_with(|| Local {
                file_key,
                name,
                path: path.to_owned(),
                bytes,
                parts: parts.len(),
                source,
            });
        Some(())
    }

    fn ollama(&mut self, root: &Path, manifest: &Path) -> Option<()> {
        let file = File::open(manifest).ok()?;
        if file.metadata().ok()?.len() > 1024 * 1024 {
            return None;
        }
        let manifest_json: Value = serde_json::from_reader(file.take(1024 * 1024)).ok()?;
        let mut layers = manifest_json["layers"]
            .as_array()?
            .iter()
            .filter(|l| l["mediaType"] == "application/vnd.ollama.image.model");
        let layer = layers.next()?;
        if layers.next().is_some() {
            return None;
        }
        let hash = layer["digest"].as_str()?.strip_prefix("sha256:")?;
        if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let path = root.join("blobs").join(format!("sha256-{hash}"));
        let name = format!(
            "{}:{}",
            manifest.parent()?.file_name()?.to_str()?,
            manifest.file_name()?.to_str()?
        );
        self.add(
            root,
            &path,
            name,
            "Ollama",
            Some(layer["size"].as_u64()?),
            false,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    fn weight(path: &Path) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut bytes = [0; 24];
        bytes[..4].copy_from_slice(b"GGUF");
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn groups_shards_and_distinguishes_equal_names_without_counting_staging() {
        let tmp = tempdir().unwrap();
        let dir = tmp.path().canonicalize().unwrap();
        for file in [
            "a/модель.gguf",
            "b/модель.gguf",
            "b/mmproj-Q8.gguf",
            ".allpaka-downloads/model.gguf",
            "other-00002-of-00002.gguf",
            "split-00001-of-00002.gguf",
            "split-00002-of-00002.gguf",
            "incomplete-00001-of-00002.gguf",
        ] {
            weight(&dir.join(file));
        }
        fs::write(dir.join("not-weights.gguf"), [0; 100]).unwrap();
        let roots = [dir.clone(), dir.clone()];
        let inventory = scan(&roots, None);
        assert_eq!(inventory.skipped, 2);
        assert_eq!(inventory.models.len(), 3);
        assert_eq!(
            inventory
                .models
                .values()
                .filter(|m| m.name == "модель")
                .count(),
            2
        );
        let model = inventory.models.values().find(|m| m.parts == 2).unwrap();
        assert_eq!(model.bytes, 48);
        assert!(model.path.ends_with("split-00001-of-00002.gguf"));
        fs::write(
            dir.join("split-00002-of-00002.gguf"),
            [b"GGUF".as_slice(), &[0; 21]].concat(),
        )
        .unwrap();
        assert!(!scan(&roots, None).models.contains_key(&model.file_key));
    }

    #[test]
    fn managed_publications_are_visible_to_other_libraries_and_the_server() {
        let tmp = tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let job = root.join(format!("gguf-{}", "a".repeat(24)));
        weight(&job.join("weights.gguf"));
        fs::write(job.join("allpaka.json"), "{}").unwrap();
        assert!(scan(std::slice::from_ref(&root), Some(&root))
            .models
            .is_empty());
        let inventory = scan(std::slice::from_ref(&root), None);
        assert_eq!(inventory.models.len(), 1);
    }

    #[test]
    fn ollama_needs_a_single_weight_layer_with_matching_size() {
        let tmp = tempdir().unwrap();
        let root = tmp.path().canonicalize().unwrap();
        let hash = "c".repeat(64);
        let path = root.join("blobs").join(format!("sha256-{hash}"));
        weight(&path);
        let tags = root.join("manifests/registry.ollama.ai/library/foo");
        fs::create_dir_all(&tags).unwrap();
        let layer = json!({"mediaType":"application/vnd.ollama.image.model","digest":format!("sha256:{hash}"),"size":24});
        let save = |tag: &str, layers: Value| {
            fs::write(tags.join(tag), json!({"layers":layers}).to_string()).unwrap();
        };
        save(
            "small",
            json!([{"mediaType":"application/vnd.ollama.image.template"},layer]),
        );
        save("duplicate", json!([layer, layer]));
        let mut wrong = layer;
        wrong["size"] = json!(100);
        save("wrong", json!([wrong]));
        let inventory = scan(&[root], None);
        assert_eq!(inventory.models.len(), 1);
        assert_eq!(inventory.skipped, 2);
        let file = inventory
            .models
            .get(&local_file_key(&path).unwrap())
            .unwrap();
        assert_eq!(file.name, "foo:small");
        assert_eq!(file.source, "Ollama");
        assert_eq!(file.bytes, 24);
    }

    #[cfg(unix)]
    #[test]
    fn only_in_root_snapshot_links_to_blobs_are_discovered() {
        use std::os::unix::fs::symlink;
        let tmp = tempdir().unwrap();
        let root = tmp.path().join("hub");
        let repo = root.join("models--org--model");
        let snap = repo.join("snapshots/main");
        let inside = repo.join("blobs/digest");
        let outside = tmp.path().join("blobs/outside");
        weight(&inside);
        weight(&outside);
        fs::create_dir_all(&snap).unwrap();
        symlink(&inside, snap.join("ok.gguf")).unwrap();
        symlink(&outside, snap.join("bad.gguf")).unwrap();
        symlink(&inside, repo.join("also-bad.gguf")).unwrap();
        symlink(&repo, repo.join("loop")).unwrap();
        let inventory = scan(&[root], None);
        assert_eq!(inventory.skipped, 2);
        assert_eq!(inventory.models.len(), 1);
        let file = inventory
            .models
            .get(&local_file_key(&inside).unwrap())
            .unwrap();
        assert_eq!(file.source, "Hugging Face");
        assert_eq!(file.name, "ok");
    }
}
