//! Safetensors container loading, SHA-256 verification, and tensor decoding for [`HaasWeights`].

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::packing::{
    dequantize_q4_to_f32, dequantize_ternary_to_f32, QuantKind, TensorSpec, FORMAT, TRITS_PER_BYTE,
};
use crate::HaasError;

use super::ternary::dequantize_ternary_arbitrary;
use super::{
    Int8Matrix, LinearWeight, Q4Matrix, TernaryMatrix, HAAS_SAFETENSORS_SHA256, MODE_TAG_TENSOR,
    SPEAKER_MOD_BIAS_TENSOR, SPEAKER_MOD_WEIGHT_TENSOR,
};

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Backing::Mmap(m) => m.as_ref(),
            Backing::Owned(v) => v.as_slice(),
        }
    }
}

struct TensorEntry {
    dtype: Dtype,
    shape: Vec<usize>,
    range: Range<usize>,
}

/// Loaded `haas-ja-ternary.safetensors` container with parsed `haas-ja-redux-v1` metadata.
pub struct HaasWeights {
    backing: Backing,
    specs: HashMap<String, TensorSpec>,
    tensors: HashMap<String, TensorEntry>,
}

impl HaasWeights {
    /// Opens and memory-maps a `haas-ja-ternary.safetensors` file.
    pub fn load(path: &Path) -> Result<Self, HaasError> {
        let file = File::open(path)?;
        // SAFETY: Read-only memory map of an immutable model weights file.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_backing(Backing::Mmap(mmap))
    }

    /// Loads `HaasWeights` from an in-memory safetensors byte slice (useful for tests).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, HaasError> {
        Self::from_backing(Backing::Owned(bytes.to_vec()))
    }

    fn from_backing(backing: Backing) -> Result<Self, HaasError> {
        let bytes = backing.as_bytes();
        let (_, metadata) = SafeTensors::read_metadata(bytes)?;
        let meta = metadata
            .metadata()
            .as_ref()
            .ok_or(HaasError::MissingMetadata("__metadata__"))?;

        let format = meta
            .get("format")
            .ok_or(HaasError::MissingMetadata("format"))?;
        if format != FORMAT {
            return Err(HaasError::InvalidFormat(format.clone()));
        }

        let spec_json = meta.get("spec").ok_or(HaasError::MissingMetadata("spec"))?;
        let specs: HashMap<String, TensorSpec> = serde_json::from_str(spec_json)?;

        let st = SafeTensors::deserialize(bytes)?;
        let base_ptr = bytes.as_ptr() as usize;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.iter() {
            let data = view.data();
            let start = (data.as_ptr() as usize)
                .checked_sub(base_ptr)
                .ok_or_else(|| {
                    HaasError::InvalidFormat(format!("tensor `{name}` pointer out of range"))
                })?;
            let end = start + data.len();
            if end > bytes.len() {
                return Err(HaasError::InvalidFormat(format!(
                    "tensor `{name}` slice exceeds buffer"
                )));
            }
            tensors.insert(
                name.to_string(),
                TensorEntry {
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    range: start..end,
                },
            );
        }

        Ok(Self {
            backing,
            specs,
            tensors,
        })
    }

    /// Verifies that the file at `path` matches `HAAS_SAFETENSORS_SHA256`.
    pub fn verify_sha256(path: &Path) -> Result<bool, HaasError> {
        Self::verify_sha256_expected(path, HAAS_SAFETENSORS_SHA256)
    }

    /// Verifies that the file at `path` matches `expected_hex` (case-insensitive hex).
    pub fn verify_sha256_expected(path: &Path, expected_hex: &str) -> Result<bool, HaasError> {
        let mut file = File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut hex, "{b:02x}");
        }
        Ok(hex.eq_ignore_ascii_case(expected_hex))
    }

    /// Returns the total number of quantized tensors declared in `__metadata__["spec"]`.
    pub fn quantized_tensor_count(&self) -> usize {
        self.specs.len()
    }

    /// Returns the distinct [`QuantKind`] values declared in `__metadata__["spec"]`.
    pub fn spec_quant_kinds(&self) -> Vec<QuantKind> {
        let (mut has_ternary, mut has_int8, mut has_q4) = (false, false, false);
        for spec in self.specs.values() {
            match spec.kind {
                QuantKind::Ternary => has_ternary = true,
                QuantKind::Int8 => has_int8 = true,
                QuantKind::Q4 => has_q4 = true,
            }
        }
        let mut out = Vec::with_capacity(3);
        if has_ternary {
            out.push(QuantKind::Ternary);
        }
        if has_int8 {
            out.push(QuantKind::Int8);
        }
        if has_q4 {
            out.push(QuantKind::Q4);
        }
        out
    }

    /// Returns `true` if the v1.5 intended-mode tag tensor is present.
    pub fn has_mode_tags(&self) -> bool {
        self.has_tensor(MODE_TAG_TENSOR)
    }

    /// Loads the optional v1.5 intended-mode tag tensor (`[1, 640]` or `[640]`).
    pub fn mode_tag_intended(&self) -> Result<Option<Vec<f32>>, HaasError> {
        if !self.has_mode_tags() {
            return Ok(None);
        }
        let shape = self.get_shape(MODE_TAG_TENSOR)?;
        if shape != [1, 640] && shape != [640] {
            return Err(HaasError::ShapeMismatch(format!(
                "`{MODE_TAG_TENSOR}` expected shape [1, 640] or [640], got {shape:?}"
            )));
        }
        let vals = self.get_f32(MODE_TAG_TENSOR)?;
        if vals.len() != 640 {
            return Err(HaasError::ShapeMismatch(format!(
                "`{MODE_TAG_TENSOR}` expected 640 elements, got {}",
                vals.len()
            )));
        }
        Ok(Some(vals))
    }

    /// Returns `true` if both v1.5 speaker modulation weight and bias tensors are present.
    pub fn has_speaker_modulation(&self) -> bool {
        self.has_tensor(SPEAKER_MOD_WEIGHT_TENSOR) && self.has_tensor(SPEAKER_MOD_BIAS_TENSOR)
    }

    /// Loads optional v1.5 speaker modulation `(weight, bias)` tensors.
    /// Returns `Ok(None)` if neither tensor is present; errors if only one is present or shapes mismatch.
    pub fn speaker_modulation(&self) -> Result<Option<(Vec<f32>, Vec<f32>)>, HaasError> {
        let has_w = self.has_tensor(SPEAKER_MOD_WEIGHT_TENSOR);
        let has_b = self.has_tensor(SPEAKER_MOD_BIAS_TENSOR);
        match (has_w, has_b) {
            (false, false) => Ok(None),
            (true, false) => Err(HaasError::MissingTensor(
                SPEAKER_MOD_BIAS_TENSOR.to_string(),
            )),
            (false, true) => Err(HaasError::MissingTensor(
                SPEAKER_MOD_WEIGHT_TENSOR.to_string(),
            )),
            (true, true) => {
                let w_shape = self.get_shape(SPEAKER_MOD_WEIGHT_TENSOR)?;
                if w_shape != [2048, 192] {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_WEIGHT_TENSOR}` expected shape [2048, 192], got {w_shape:?}"
                    )));
                }
                let b_shape = self.get_shape(SPEAKER_MOD_BIAS_TENSOR)?;
                if b_shape != [2048] {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_BIAS_TENSOR}` expected shape [2048], got {b_shape:?}"
                    )));
                }
                let weight = self.get_f32(SPEAKER_MOD_WEIGHT_TENSOR)?;
                let bias = self.get_f32(SPEAKER_MOD_BIAS_TENSOR)?;
                if weight.len() != 2048 * 192 {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_WEIGHT_TENSOR}` expected {} elements, got {}",
                        2048 * 192,
                        weight.len()
                    )));
                }
                if bias.len() != 2048 {
                    return Err(HaasError::ShapeMismatch(format!(
                        "`{SPEAKER_MOD_BIAS_TENSOR}` expected 2048 elements, got {}",
                        bias.len()
                    )));
                }
                Ok(Some((weight, bias)))
            }
        }
    }

    /// Returns the raw embedded SentencePiece `.model` protobuf bytes from the `vocab` tensor.
    pub fn vocab_bytes(&self) -> Result<&[u8], HaasError> {
        let entry = self
            .tensors
            .get("vocab")
            .ok_or_else(|| HaasError::MissingTensor("vocab".to_string()))?;
        if entry.dtype != Dtype::U8 {
            return Err(HaasError::InvalidFormat(format!(
                "expected U8 dtype for `vocab`, found {:?}",
                entry.dtype
            )));
        }
        Ok(&self.backing.as_bytes()[entry.range.clone()])
    }

    /// Returns `true` if a tensor with `name` exists in the safetensors archive.
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Returns the logical unpacked shape of tensor `name`.
    pub fn get_shape(&self, name: &str) -> Result<Vec<usize>, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            return Ok(spec.shape.clone());
        }
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        Ok(entry.shape.clone())
    }

    /// Loads tensor `name` as `Vec<f32>`, supporting `F32`, `BF16`, `F16`, `int8`-spec,
    /// `q4`-spec, and `ternary`-spec tensors.
    pub fn get_f32(&self, name: &str) -> Result<Vec<f32>, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            return self.dequantize_spec_f32(name, spec);
        }
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        self.decode_raw_f32(name, entry)
    }

    /// Optional variant of [`Self::get_f32`]; returns `None` when tensor `name` is absent.
    pub fn get_f32_opt(&self, name: &str) -> Option<Vec<f32>> {
        if !self.has_tensor(name) {
            return None;
        }
        self.get_f32(name).ok()
    }

    /// Loads a 2D linear layer weight while keeping ternary, int8, and Q4 weights compressed.
    pub fn get_linear(&self, name: &str) -> Result<LinearWeight, HaasError> {
        if let Some(spec) = self.specs.get(name) {
            let (rows, cols) = match spec.shape.as_slice() {
                [r, c] => (*r, *c),
                [r, c, 1] => (*r, *c),
                _ => {
                    return Err(HaasError::InvalidFormat(format!(
                        "linear tensor `{name}` must be 2D (or [rows, cols, 1]), got shape {:?}",
                        spec.shape
                    )));
                }
            };
            if spec.width == 0 {
                return Err(HaasError::InvalidFormat(format!(
                    "tensor `{name}` has zero group width"
                )));
            }
            let numel = rows * cols;
            let scales = self.read_scales(name, numel, spec.width)?;

            match spec.kind {
                QuantKind::Ternary => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::U8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "ternary tensor `{name}` must be U8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    let needed = numel.div_ceil(TRITS_PER_BYTE);
                    if raw.len() < needed {
                        return Err(HaasError::InvalidFormat(format!(
                            "ternary tensor `{name}` has {} bytes, expected at least {needed}",
                            raw.len()
                        )));
                    }
                    let (packed_lut, scales_blocked) = TernaryMatrix::build_packed_lut(
                        &raw[..needed],
                        &scales,
                        rows,
                        cols,
                        spec.width,
                    );
                    // Free redundant base-3 `packed` and `scales` once `packed_lut` is built.
                    let (packed, scales) = if !packed_lut.is_empty() {
                        (Vec::new(), Vec::new())
                    } else {
                        (raw[..needed].to_vec(), scales)
                    };
                    Ok(LinearWeight::Ternary(TernaryMatrix {
                        packed,
                        packed_lut,
                        scales_blocked,
                        scales,
                        group_width: spec.width,
                        rows,
                        cols,
                    }))
                }
                QuantKind::Int8 => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::I8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "int8 tensor `{name}` must be I8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    if raw.len() != numel {
                        return Err(HaasError::InvalidFormat(format!(
                            "int8 tensor `{name}` has {} bytes, expected {numel}",
                            raw.len()
                        )));
                    }
                    let data: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                    Ok(LinearWeight::Int8(Int8Matrix {
                        data,
                        scales,
                        group_width: spec.width,
                        shape: spec.shape.clone(),
                    }))
                }
                QuantKind::Q4 => {
                    let entry = self
                        .tensors
                        .get(name)
                        .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
                    if entry.dtype != Dtype::U8 {
                        return Err(HaasError::InvalidFormat(format!(
                            "q4 tensor `{name}` must be U8, found {:?}",
                            entry.dtype
                        )));
                    }
                    let raw = &self.backing.as_bytes()[entry.range.clone()];
                    let needed = numel.div_ceil(2);
                    if raw.len() != needed {
                        return Err(HaasError::InvalidFormat(format!(
                            "q4 tensor `{name}` has {} bytes, expected {needed}",
                            raw.len()
                        )));
                    }
                    Ok(LinearWeight::Q4(Q4Matrix {
                        packed: raw.to_vec(),
                        scales,
                        group_width: spec.width,
                        rows,
                        cols,
                    }))
                }
            }
        } else {
            let entry = self
                .tensors
                .get(name)
                .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
            let (rows, cols) = match entry.shape.as_slice() {
                [r, c] => (*r, *c),
                [r, c, 1] => (*r, *c),
                _ => {
                    return Err(HaasError::InvalidFormat(format!(
                        "linear tensor `{name}` must be 2D (or [rows, cols, 1]), got shape {:?}",
                        entry.shape
                    )));
                }
            };
            let data = self.decode_raw_f32(name, entry)?;
            Ok(LinearWeight::F32 { data, rows, cols })
        }
    }

    fn read_scales(&self, name: &str, numel: usize, width: usize) -> Result<Vec<f32>, HaasError> {
        let scale_name = format!("{name}_scale");
        let scale_entry = self
            .tensors
            .get(&scale_name)
            .ok_or_else(|| HaasError::MissingTensor(scale_name.clone()))?;
        let scales = self.decode_raw_f32(&scale_name, scale_entry)?;
        let expected_groups = numel.div_ceil(width);
        if scales.len() < expected_groups {
            return Err(HaasError::InvalidFormat(format!(
                "scale tensor `{scale_name}` has {} values, expected at least {expected_groups}",
                scales.len()
            )));
        }
        Ok(scales)
    }

    fn dequantize_spec_f32(&self, name: &str, spec: &TensorSpec) -> Result<Vec<f32>, HaasError> {
        if spec.width == 0 {
            return Err(HaasError::InvalidFormat(format!(
                "tensor `{name}` has zero group width"
            )));
        }
        let numel = spec.numel();
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| HaasError::MissingTensor(name.to_string()))?;
        let scales = self.read_scales(name, numel, spec.width)?;
        let raw = &self.backing.as_bytes()[entry.range.clone()];

        match spec.kind {
            QuantKind::Ternary => {
                if entry.dtype != Dtype::U8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "ternary tensor `{name}` must be U8, found {:?}",
                        entry.dtype
                    )));
                }
                let needed = numel.div_ceil(TRITS_PER_BYTE);
                if raw.len() < needed {
                    return Err(HaasError::InvalidFormat(format!(
                        "ternary tensor `{name}` has {} bytes, expected at least {needed}",
                        raw.len()
                    )));
                }
                let mut out = vec![0.0f32; numel];
                if scales.len() * spec.width == numel {
                    dequantize_ternary_to_f32(&raw[..needed], &scales, spec.width, &mut out);
                } else {
                    dequantize_ternary_arbitrary(&raw[..needed], &scales, spec.width, &mut out);
                }
                Ok(out)
            }
            QuantKind::Int8 => {
                if entry.dtype != Dtype::I8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "int8 tensor `{name}` must be I8, found {:?}",
                        entry.dtype
                    )));
                }
                if raw.len() != numel {
                    return Err(HaasError::InvalidFormat(format!(
                        "int8 tensor `{name}` has {} bytes, expected {numel}",
                        raw.len()
                    )));
                }
                let mat = Int8Matrix {
                    data: raw.iter().map(|&b| b as i8).collect(),
                    scales,
                    group_width: spec.width,
                    shape: spec.shape.clone(),
                };
                Ok(mat.dequantize_f32())
            }
            QuantKind::Q4 => {
                if entry.dtype != Dtype::U8 {
                    return Err(HaasError::InvalidFormat(format!(
                        "q4 tensor `{name}` must be U8, found {:?}",
                        entry.dtype
                    )));
                }
                let needed = numel.div_ceil(2);
                if raw.len() != needed {
                    return Err(HaasError::InvalidFormat(format!(
                        "q4 tensor `{name}` has {} bytes, expected {needed}",
                        raw.len()
                    )));
                }
                let mut out = vec![0.0f32; numel];
                dequantize_q4_to_f32(raw, &scales, spec.width, &mut out);
                Ok(out)
            }
        }
    }

    fn decode_raw_f32(&self, name: &str, entry: &TensorEntry) -> Result<Vec<f32>, HaasError> {
        let raw = &self.backing.as_bytes()[entry.range.clone()];
        match entry.dtype {
            Dtype::F32 => {
                if raw.len() % 4 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "F32 tensor `{name}` byte length {} not divisible by 4",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            }
            Dtype::BF16 => {
                if raw.len() % 2 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "BF16 tensor `{name}` byte length {} not divisible by 2",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            Dtype::F16 => {
                if raw.len() % 2 != 0 {
                    return Err(HaasError::InvalidFormat(format!(
                        "F16 tensor `{name}` byte length {} not divisible by 2",
                        raw.len()
                    )));
                }
                Ok(raw
                    .chunks_exact(2)
                    .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect())
            }
            other => Err(HaasError::InvalidFormat(format!(
                "unsupported dtype {other:?} for f32 conversion of tensor `{name}`"
            ))),
        }
    }
}
