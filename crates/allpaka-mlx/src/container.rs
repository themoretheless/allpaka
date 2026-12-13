//! Container layer: read a list of safetensors files from an MLX checkpoint.
//!
//! Supports both single-file index (one `model.safetensors`) and sharded layout
//! (`model-00001-of-XXXXX.safetensors`), plus the optional `*.safetensors.index.json`.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{MlxError, Result};
use memmap2::Mmap;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<u64>,
    pub dtype: String,
    pub offset: u64,  // absolute byte offset within its shard mmap
    pub bytes: usize, // size in bytes
}

/// An MLX safetensors container analogous to `GgufFile`. Holds mmaps of all
/// shards and a combined tensor table with O(1) name lookup.
#[derive(Debug)]
pub struct MlxSafetensors {
    tensors: Vec<TensorInfo>,
    tensor_shards: Vec<usize>,
    by_name: HashMap<String, usize>,
    mmaps: Vec<memmap2::Mmap>,
}

/// `index.json` maps each tensor name to the shard filename it lives in.
struct ShardedIndex {
    files: Vec<String>,
}

impl ShardedIndex {
    fn parse(json_str: &str) -> Result<Self> {
        let obj: serde_json::Value = serde_json::from_str(json_str)?;
        let weight_map = obj
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or(MlxError::MissingWeightMap)?;
        let mut files: Vec<String> = weight_map
            .values()
            .filter_map(|v| v.as_str().map(str::to_owned))
            .collect();
        files.sort_unstable();
        files.dedup();
        Ok(Self { files })
    }
}

pub fn load<P>(root: P) -> Result<MlxSafetensors>
where
    P: AsRef<Path>,
{
    let root = root.as_ref();
    let index_path = root.join("model.safetensors.index.json");
    let shard_files: Vec<String> = if index_path.is_file() {
        let idx_txt =
            std::fs::read_to_string(&index_path).map_err(|e| MlxError::io_at(&index_path, e))?;
        let index = ShardedIndex::parse(&idx_txt)?;
        if index.files.is_empty() {
            sharded_filenames(root)
        } else {
            // Index entries are joined to `root`: reject anything that is not
            // a bare file name (absolute paths, `..`, separators).
            for f in &index.files {
                if Path::new(f).file_name() != Some(std::ffi::OsStr::new(f)) {
                    return Err(MlxError::InvalidHeader(
                        "shard in safetensors index is not a plain file name",
                    ));
                }
            }
            index.files
        }
    } else {
        vec!["model.safetensors".into()]
    };

    // Map and parse shard headers in parallel when multiple shards exist.
    let parsed_shards: Vec<(Mmap, FileInfo)> = if shard_files.len() <= 1 {
        shard_files
            .iter()
            .map(|fname| {
                let mm = mmap_shard(root.join(fname))?;
                let info = parse_safetensors_header(&mm)?;
                Ok((mm, info))
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = shard_files
                .iter()
                .map(|fname| {
                    s.spawn(move || -> Result<(Mmap, FileInfo)> {
                        let mm = mmap_shard(root.join(fname))?;
                        let info = parse_safetensors_header(&mm)?;
                        Ok((mm, info))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("shard parse thread panicked"))
                .collect::<Result<Vec<_>>>()
        })?
    };

    let total_tensors: usize = parsed_shards
        .iter()
        .map(|(_, info)| info.tensors.len())
        .sum();
    let mut tensors = Vec::with_capacity(total_tensors);
    let mut tensor_shards = Vec::with_capacity(total_tensors);
    let mut by_name = HashMap::with_capacity(total_tensors * 2);
    let mut mmaps = Vec::with_capacity(parsed_shards.len());

    for (i, (fname, (mm, info))) in shard_files.iter().zip(parsed_shards).enumerate() {
        let start = info.data_start as u64;
        mmaps.push(mm);
        for mut t in info.tensors {
            t.offset = t
                .offset
                .checked_add(start)
                .ok_or_else(|| MlxError::TensorBounds {
                    name: t.name.clone(),
                    detail: "offset overflow",
                })?;
            let raw_name = t.name;
            let prefixed_name = format!("{i}/{fname}/{raw_name}");
            t.name = prefixed_name.clone();
            let idx = tensors.len();
            by_name.entry(raw_name).or_insert(idx);
            by_name.insert(prefixed_name, idx);
            tensors.push(t);
            tensor_shards.push(i);
        }
    }

    Ok(MlxSafetensors {
        tensors,
        tensor_shards,
        by_name,
        mmaps,
    })
}

fn parse_safetensors_header(mm: &Mmap) -> Result<FileInfo> {
    let len = mm.len() as u64;
    if len < 8 {
        return Err(MlxError::EmptySafetensors);
    }
    let n_bytes = u64::from_le_bytes([mm[0], mm[1], mm[2], mm[3], mm[4], mm[5], mm[6], mm[7]]);
    let h_start = 8u64;
    let h_end = h_start
        .checked_add(n_bytes)
        .ok_or(MlxError::InvalidHeader("header size overflow"))?;
    if h_end > len {
        return Err(MlxError::InvalidHeader("header exceeds mmap"));
    }
    let hdr_txt = std::str::from_utf8(&mm[h_start as usize..h_end as usize])?;
    let hdr: serde_json::Value = serde_json::from_str(hdr_txt)?;
    let hdr_obj = hdr.as_object().ok_or(MlxError::InvalidHeader(
        "safetensors header must be a JSON object",
    ))?;
    let mut tensors = Vec::with_capacity(hdr_obj.len());
    for (name, spec) in hdr_obj.iter() {
        if name == "__metadata__" {
            continue;
        }
        if let Some(spec) = spec.as_object() {
            let dtype = spec
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_string();
            let shape = spec
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|v| v.as_u64()).collect::<Vec<_>>())
                .unwrap_or_default();
            let bounds = |detail| MlxError::TensorBounds {
                name: name.clone(),
                detail,
            };
            let offsets = spec
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| bounds("has no valid data_offsets"))?;
            let (Some(offset), Some(end_offset)) = (offsets[0].as_u64(), offsets[1].as_u64())
            else {
                return Err(bounds("has non-integer data_offsets"));
            };
            if end_offset < offset {
                return Err(bounds("data_offsets end before start"));
            }
            let nbytes =
                usize::try_from(end_offset - offset).map_err(|_| bounds("size overflow"))?;
            if let Some(elem) = plain_dtype_size(&dtype) {
                let expect = shape
                    .iter()
                    .try_fold(elem, |acc, &d| acc.checked_mul(d))
                    .ok_or_else(|| bounds("shape size overflow"))?;
                if expect != nbytes as u64 {
                    return Err(bounds("byte size does not match shape and dtype"));
                }
            }
            tensors.push(TensorInfo {
                name: name.clone(),
                shape,
                dtype,
                offset,
                bytes: nbytes,
            });
        }
    }
    // Per the safetensors format the byte buffer starts right after the
    // header: any alignment padding is part of the declared header length.
    let hdr_sz = usize::try_from(h_end).map_err(|_| MlxError::InvalidHeader("header too large"))?;
    Ok(FileInfo {
        tensors,
        data_start: hdr_sz,
    })
}

/// Element size of the standard safetensors dtypes; None for anything else
/// (packed or custom types whose byte size is not product(shape) * size).
fn plain_dtype_size(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => return None,
    })
}

fn mmap_shard<P>(path: P) -> Result<Mmap>
where
    P: AsRef<Path>,
{
    let path = path.as_ref();
    let f = std::fs::File::open(path).map_err(|e| MlxError::io_at(path, e))?;
    // SAFETY: the map is read-only and owned by the returned `Mmap`, so slices of it
    // cannot outlive the mapping. A process that truncates or rewrites the shard while
    // it is mapped would be undefined behaviour; like every mmap-based loader we
    // accept that model files are not modified while being served.
    unsafe { memmap2::Mmap::map(&f) }.map_err(|e| MlxError::io_at(path, e))
}

fn sharded_filenames(root: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(|r| r.ok())
        .filter(|entry| entry.path().is_file())
        .filter_map(|entry| {
            let name = entry.file_name().to_string_lossy().into_owned();
            (name.starts_with("model-") && name.ends_with(".safetensors")).then_some(name)
        })
        .collect();
    names.sort_unstable();
    names
}

struct FileInfo {
    tensors: Vec<TensorInfo>,
    data_start: usize,
}

pub fn tensor_data<'a>(f: &'a MlxSafetensors, t: &TensorInfo) -> Result<&'a [u8]> {
    if f.mmaps.is_empty() {
        return Err(MlxError::EmptyContainer);
    }
    let shard_idx = f
        .by_name
        .get(&t.name)
        .and_then(|&idx| f.tensor_shards.get(idx).copied())
        .ok_or_else(|| MlxError::TensorBounds {
            name: t.name.clone(),
            detail: "is not in this container",
        })?;
    let mm = f.mmaps.get(shard_idx).ok_or(MlxError::EmptyContainer)?;
    let off = usize::try_from(t.offset).map_err(|_| MlxError::TensorBounds {
        name: t.name.clone(),
        detail: "offset overflow",
    })?;
    let end = off
        .checked_add(t.bytes)
        .ok_or_else(|| MlxError::TensorBounds {
            name: t.name.clone(),
            detail: "size overflow",
        })?;
    if end > mm.len() {
        return Err(MlxError::TensorBounds {
            name: t.name.clone(),
            detail: "out of bounds",
        });
    }
    Ok(&mm[off..end])
}

impl MlxSafetensors {
    /// Get a tensor by name in O(1) from the loaded safetensors files.
    /// Matches either the full prefixed name (`"{shard}/{file}/{name}"`) or the raw tensor name.
    #[inline]
    pub fn tensor_by_name(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Get total number of tensors loaded.
    #[inline]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if no tensors were loaded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterate over all loaded tensors.
    #[inline]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("allpaka-mlx-{tag}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A minimal single-header safetensors file. No alignment padding: the
    /// parser uses the declared header length, as the format allows.
    fn safetensors(entries: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
        let mut offset = 0u64;
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, data) in entries {
            header.insert(
                (*name).to_string(),
                json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + data.len() as u64],
                }),
            );
            offset += data.len() as u64;
            payload.extend_from_slice(data);
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(&header);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn single_file_tensor_table_and_data_offsets_are_exact() {
        let dir = temp_dir("single");
        let weights = [1.0f32, -2.0, 3.5, 0.0];
        let bytes: Vec<u8> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors(&[("w", "F32", vec![2, 2], bytes.clone())]),
        )
        .unwrap();

        let file = load(&dir).unwrap();
        assert_eq!(file.len(), 1);
        assert!(!file.is_empty());
        let tensor = file.tensor_by_name("w").unwrap();
        assert_eq!(tensor.dtype, "F32");
        assert_eq!(tensor.shape, vec![2, 2]);
        assert_eq!(tensor.bytes, 16);
        assert_eq!(tensor_data(&file, tensor).unwrap(), bytes.as_slice());
        assert!(file.tensor_by_name("missing").is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn sharded_index_joins_each_tensor_to_its_own_shard() {
        let dir = temp_dir("sharded");
        let first = safetensors(&[("a", "F16", vec![1], vec![1, 2])]);
        let second = safetensors(&[("b", "F16", vec![2], vec![3, 4, 5, 6])]);
        std::fs::write(dir.join("model-00001-of-00002.safetensors"), &first).unwrap();
        std::fs::write(dir.join("model-00002-of-00002.safetensors"), &second).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            json!({"weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors",
            }})
            .to_string(),
        )
        .unwrap();

        let file = load(&dir).unwrap();
        assert_eq!(file.len(), 2);
        let a = file.tensor_by_name("a").unwrap();
        assert_eq!(tensor_data(&file, a).unwrap(), [1, 2]);
        let b = file.tensor_by_name("b").unwrap();
        assert_eq!(tensor_data(&file, b).unwrap(), [3, 4, 5, 6]);
        // The prefixed name addresses the same tensor in its shard.
        let prefixed = file
            .tensor_by_name("0/model-00001-of-00002.safetensors/a")
            .unwrap();
        assert_eq!(prefixed.offset, a.offset);
        assert_eq!(
            file.tensor_by_name("1/model-00002-of-00002.safetensors/b")
                .unwrap()
                .offset,
            b.offset
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn shard_paths_that_leave_the_checkpoint_are_rejected() {
        let dir = temp_dir("escape");
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            json!({"weight_map": {"a": "../outside.safetensors"}}).to_string(),
        )
        .unwrap();
        assert!(load(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_declared_size_that_does_not_match_dtype_and_shape_is_rejected() {
        let dir = temp_dir("mismatch");
        // F32 with shape [2] declares four elements' worth of bytes, stores four bytes.
        std::fs::write(
            dir.join("model.safetensors"),
            safetensors(&[("w", "F32", vec![2], vec![0; 4])]),
        )
        .unwrap();
        assert!(load(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn truncated_headers_are_rejected_and_unknown_dtypes_keep_their_bytes() {
        let dir = temp_dir("empty");
        std::fs::write(dir.join("model.safetensors"), [0u8; 4]).unwrap();
        assert!(load(&dir).is_err());
        std::fs::remove_dir_all(dir).unwrap();

        assert_eq!(plain_dtype_size("BF16"), Some(2));
        assert_eq!(plain_dtype_size("F32"), Some(4));
        assert_eq!(plain_dtype_size("Q4_0"), None);
    }
}
