//! Dequantisation of GGML block formats to f32, backed by [`allpaka_dtype::dequant`].

use crate::error::{GgufError, Result};
use crate::tensors::GgmlType;
pub use allpaka_dtype::dequant::{bf16_to_f32, f16_to_f32, scale_min_k4};

fn map_err(ty: GgmlType, err: allpaka_dtype::DtypeError) -> GgufError {
    let detail = match ty {
        GgmlType::MlxQ4 | GgmlType::MlxQ8 => {
            format!("mlx affine type {ty:?} is dequantised by allpaka-mlx")
        }
        _ => err.to_string(),
    };
    GgufError::Dequant {
        tensor: None,
        detail,
    }
}

/// Dequantise `data` holding `elements` values of type `ty`.
pub fn dequant(ty: GgmlType, data: &[u8], elements: usize) -> Result<Vec<f32>> {
    allpaka_dtype::dequant::dequant(ty, data, elements).map_err(|e| map_err(ty, e))
}

/// Dequantise `data` holding `dst.len()` values of type `ty` into an existing slice without heap allocations.
pub fn dequant_into(ty: GgmlType, data: &[u8], dst: &mut [f32]) -> Result<()> {
    allpaka_dtype::dequant::dequant_into(ty, data, dst).map_err(|e| map_err(ty, e))
}
