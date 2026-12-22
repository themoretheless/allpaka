//! MLX weight container format (safetensors) and affine quantization.
//!
//! Two layers:
//! * Container — read a list of `.safetensors` files, parse the metadata header,
//!   produce a flat tensor table with data offsets. This is analogous to
//!   `GgufFile`, but supports multi-part safetensors index.json layouts.
//! * Quant formats — affine group quantization (MLX "affine" mode): 4-bit / 8-bit
//!   weights stored as little-endian u32 words plus one bfloat16 scale and one
//!   bfloat16 bias per group. Dequantize row-by-row to f32 for the CPU reference;
//!   GPU kernels can operate directly on the packed layout.
//! * Import — a whole checkpoint directory as a GGUF the engine runs.
//! * FFI bindings — raw declarations to libmlxc.dylib for runtime ops like
//!   repacking weights into allpaka blocks and loading tensors sparsely.

mod container;
mod dequant;
pub mod error;
mod ffi;
mod import;
mod shapes;

pub use container::{tensor_data, MlxSafetensors, TensorInfo};
pub use dequant::{
    bf16_to_f32, dequant_mlx_q4_block, dequant_mlx_q4_block_slice, dequant_mlx_q8_block,
    dequant_mlx_q8_block_slice,
};
pub use error::{MlxError, Result};
pub use ffi::{
    free_mlx_blob, mlx_dtype_t, mlx_load_tensor_sparse, mlx_repack_to_allpaka, GgmlType, MlxBlob,
};
pub use import::{import, Imported};
pub use shapes::{flatten_for_matmul, is_3d_expert_shape, json_to_shape, MlxShape};

/// A quantized tensor dtype in MLX's affine style. Matches GgmlType variants
/// MlxQ4/MlxQ8 added in allpaka-gguf so we can repack into a single block and
/// share with every other quantised matrix in the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlxQuantType {
    /// Eight 4-bit elements in a u32 word, 64 elements per group, bf16 scale/bias.
    Q4Affine,
    /// Four 8-bit elements in a u32 word, 64 elements per group, bf16 scale/bias.
    Q8Affine,
}

impl MlxQuantType {
    pub fn bits(self) -> u32 {
        match self {
            MlxQuantType::Q4Affine => 4,
            MlxQuantType::Q8Affine => 8,
        }
    }

    pub fn bytes_per_block(self, group_size: usize) -> usize {
        let el = group_size;
        let words_per_group = el.div_ceil(self.elements_per_word());
        words_per_group * 4 + 4 // u16 scale + u16 bias (stored as bf16)
    }

    pub fn elements_per_word(&self) -> usize {
        match self {
            MlxQuantType::Q4Affine => 8,
            MlxQuantType::Q8Affine => 4,
        }
    }
}

/// Parse an MLX checkpoint directory containing `*.safetensors`.
pub fn load_safetensors<P>(path: P) -> Result<MlxSafetensors>
where
    P: AsRef<std::path::Path>,
{
    container::load(path.as_ref())
}
