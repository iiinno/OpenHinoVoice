//! Production-grade safetensors weight loader for `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary`
//! (`haas-ja-ternary.safetensors`, format `"haas-ja-redux-v1"`).
//!
//! Keeps ternary linear weights compressed in base-3 (5 trits/byte) and performs
//! on-the-fly LUT-based GEMV / batched GEMM without materializing full f32 matrices.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};

use crate::packing::{
    dequantize_ternary_to_f32, ternary_gemv_tl1_f32, QuantKind, TensorSpec, FORMAT, TERNARY_LUT,
    TRITS_PER_BYTE,
};
use crate::HaasError;

/// Official Hugging Face download URL for `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_URL: &str =
    "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/haas-ja-ternary.safetensors";

/// Expected lowercase hex SHA-256 checksum of `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_SHA256: &str =
    "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f";

/// Expected exact byte size of `haas-ja-ternary.safetensors`.
pub const HAAS_SAFETENSORS_BYTES: u64 = 174_627_045;

/// Compressed base-3 ternary 2D weight matrix (5 trits/byte) with per-group f32 scales.
#[derive(Debug, Clone)]
pub struct TernaryMatrix {
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub group_width: usize,
    pub rows: usize,
    pub cols: usize,
}

impl TernaryMatrix {
    /// Computes `out = W * x` decoding base-3 trits on the fly with zero full-matrix f32 allocation.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.cols, "TernaryMatrix::matvec input length mismatch");
        assert_eq!(out.len(), self.rows, "TernaryMatrix::matvec output length mismatch");
        assert!(self.group_width > 0, "TernaryMatrix group_width must be non-zero");

        if self.rows == 0 || self.cols == 0 {
            out.fill(0.0);
            return;
        }

        let total = self.rows * self.cols;
        if self.cols % TRITS_PER_BYTE == 0
            && self.cols % self.group_width == 0
            && self.group_width % TRITS_PER_BYTE == 0
            && self.scales.len() * self.group_width == total
        {
            ternary_gemv_tl1_f32(
                &self.packed,
                &self.scales,
                self.group_width,
                self.rows,
                self.cols,
                x,
                out,
            );
            return;
        }

        let packed = &self.packed;
        let scales = &self.scales;
        let gw = self.group_width;
        let cols = self.cols;

        for (r, out_val) in out.iter_mut().enumerate() {
            let row_start = r * cols;
            let mut acc = 0.0f32;
            let mut c = 0usize;
            while c < cols {
                let mut flat = row_start + c;
                let scale = scales[flat / gw];
                let step = (gw - (flat % gw)).min(cols - c);
                let end_c = c + step;
                let mut group_dot = 0.0f32;

                // Align to 5-trit byte boundary when needed.
                while c < end_c && (flat % TRITS_PER_BYTE) != 0 {
                    let trit = TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize]
                        [flat % TRITS_PER_BYTE];
                    group_dot += (trit as f32) * x[c];
                    flat += 1;
                    c += 1;
                }

                // Fast unrolled 5-trit byte loop using the precomputed 256x5 LUT.
                while c + TRITS_PER_BYTE <= end_c {
                    let trits = &TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize];
                    group_dot += (trits[0] as f32) * x[c]
                        + (trits[1] as f32) * x[c + 1]
                        + (trits[2] as f32) * x[c + 2]
                        + (trits[3] as f32) * x[c + 3]
                        + (trits[4] as f32) * x[c + 4];
                    flat += TRITS_PER_BYTE;
                    c += TRITS_PER_BYTE;
                }

                // Remaining tail trits in this group/row.
                while c < end_c {
                    let trit = TERNARY_LUT[packed[flat / TRITS_PER_BYTE] as usize]
                        [flat % TRITS_PER_BYTE];
                    group_dot += (trit as f32) * x[c];
                    flat += 1;
                    c += 1;
                }

                acc += group_dot * scale;
            }
            *out_val = acc;
        }
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    ///
    /// Uses a row-parallel, group-32 register-blocked SIMD FMA micro-kernel that unpacks each
    /// 32-trit group from base-3 ONCE and reuses it across all `t` frames, reducing weight
    /// memory bandwidth by `t`x while keeping the 5-trits/byte compressed footprint.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(x.len(), t * self.cols, "TernaryMatrix::matmul_batch input length mismatch");
        assert_eq!(out.len(), t * self.rows, "TernaryMatrix::matmul_batch output length mismatch");

        if t == 0 || self.rows == 0 {
            return;
        }
        if self.cols == 0 {
            out.fill(0.0);
            return;
        }

        if self.group_width == 32 && self.cols % 32 == 0 && t >= 2 {
            self.matmul_batch_gw32(x, t, out);
            return;
        }

        if t >= 4 {
            out.par_chunks_exact_mut(self.rows)
                .zip(x.par_chunks_exact(self.cols))
                .for_each(|(out_row, x_row)| {
                    self.matvec(x_row, out_row);
                });
        } else {
            for frame in 0..t {
                let x_row = &x[frame * self.cols..(frame + 1) * self.cols];
                let out_row = &mut out[frame * self.rows..(frame + 1) * self.rows];
                self.matvec(x_row, out_row);
            }
        }
    }

    fn matmul_batch_gw32(&self, x: &[f32], t: usize, out: &mut [f32]) {
        let rows = self.rows;
        let cols = self.cols;
        let groups_per_row = cols / 32;
        let packed = &self.packed;
        let scales = &self.scales;

        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        let use_avx2 =
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");

        // Compute row-major `[rows, t]` in parallel with zero false sharing, then transpose to `[t, rows]`.
        let mut out_t = vec![0.0f32; rows * t];
        out_t
            .par_chunks_exact_mut(t)
            .enumerate()
            .for_each(|(r, acc)| {
                let row_flat_start = r * cols;
                let row_scale_base = r * groups_per_row;
                let mut w_buf = [0.0f32; 32];

                for g in 0..groups_per_row {
                    let scale = scales[row_scale_base + g];
                    let flat0 = row_flat_start + g * 32;
                    unpack_32_scaled(packed, flat0, scale, &mut w_buf);

                    let c0 = g * 32;
                    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
                    if use_avx2 {
                        // SAFETY: AVX2 + FMA checked above; slices are guaranteed >= 32 elements.
                        unsafe {
                            dot32_frames_avx2(&w_buf, x, cols, c0, acc);
                        }
                        continue;
                    }
                    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
                    {
                        // SAFETY: NEON is mandatory on aarch64.
                        unsafe {
                            dot32_frames_neon(&w_buf, x, cols, c0, acc);
                        }
                        continue;
                    }
                    #[allow(unreachable_code)]
                    dot32_frames_scalar(&w_buf, x, cols, c0, acc);
                }
            });

        // Transpose `[rows, t]` -> `[t, rows]`
        for f in 0..t {
            let dst = &mut out[f * rows..(f + 1) * rows];
            for r in 0..rows {
                dst[r] = out_t[r * t + f];
            }
        }
    }

    /// Dequantizes the entire ternary matrix to a dense row-major `[rows, cols]` `Vec<f32>`.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let total = self.rows * self.cols;
        if total == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; total];
        if self.scales.len() * self.group_width == total {
            dequantize_ternary_to_f32(&self.packed, &self.scales, self.group_width, &mut out);
        } else {
            dequantize_ternary_arbitrary(
                &self.packed,
                &self.scales,
                self.group_width,
                &mut out,
            );
        }
        out
    }
}

/// Group-quantized `i8` tensor with per-group f32 scales.
#[derive(Debug, Clone)]
pub struct Int8Matrix {
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
    pub group_width: usize,
    pub shape: Vec<usize>,
}

impl Int8Matrix {
    /// Dequantizes all elements to `Vec<f32>` in row-major order.
    pub fn dequantize_f32(&self) -> Vec<f32> {
        assert!(self.group_width > 0, "Int8Matrix group_width must be non-zero");
        let mut out = vec![0.0f32; self.data.len()];
        for (g, &scale) in self.scales.iter().enumerate() {
            let start = g * self.group_width;
            if start >= self.data.len() {
                break;
            }
            let end = (start + self.group_width).min(self.data.len());
            for i in start..end {
                out[i] = (self.data[i] as f32) * scale;
            }
        }
        out
    }

    /// Computes `out = W * x` for a 2D `[rows, cols]` int8 matrix on the fly.
    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(self.shape.len(), 2, "Int8Matrix::matvec requires a 2D matrix");
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(x.len(), cols, "Int8Matrix::matvec input length mismatch");
        assert_eq!(out.len(), rows, "Int8Matrix::matvec output length mismatch");
        assert!(self.group_width > 0, "Int8Matrix group_width must be non-zero");

        if rows == 0 || cols == 0 {
            out.fill(0.0);
            return;
        }

        let gw = self.group_width;
        for (r, out_val) in out.iter_mut().enumerate() {
            let row_start = r * cols;
            let mut acc = 0.0f32;
            let mut c = 0usize;
            while c < cols {
                let flat = row_start + c;
                let scale = self.scales[flat / gw];
                let step = (gw - (flat % gw)).min(cols - c);
                let d_slice = &self.data[flat..flat + step];
                let x_slice = &x[c..c + step];
                let mut group_dot = 0.0f32;
                for k in 0..step {
                    group_dot += (d_slice[k] as f32) * x_slice[k];
                }
                acc += group_dot * scale;
                c += step;
            }
            *out_val = acc;
        }
    }

    /// Computes batched matrix multiplication where `x` is `[t, cols]` and `out` is `[t, rows]`.
    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        assert_eq!(self.shape.len(), 2, "Int8Matrix::matmul_batch requires a 2D matrix");
        let rows = self.shape[0];
        let cols = self.shape[1];
        assert_eq!(x.len(), t * cols, "Int8Matrix::matmul_batch input length mismatch");
        assert_eq!(out.len(), t * rows, "Int8Matrix::matmul_batch output length mismatch");

        if t == 0 || rows == 0 {
            return;
        }
        if cols == 0 {
            out.fill(0.0);
            return;
        }

        if t >= 4 {
            out.par_chunks_exact_mut(rows)
                .zip(x.par_chunks_exact(cols))
                .for_each(|(out_row, x_row)| {
                    self.matvec(x_row, out_row);
                });
        } else {
            for frame in 0..t {
                let x_row = &x[frame * cols..(frame + 1) * cols];
                let out_row = &mut out[frame * rows..(frame + 1) * rows];
                self.matvec(x_row, out_row);
            }
        }
    }
}

/// Polymorphic linear layer weight supporting compressed ternary, int8, or dense f32.
#[derive(Debug, Clone)]
pub enum LinearWeight {
    Ternary(TernaryMatrix),
    Int8(Int8Matrix),
    F32 {
        data: Vec<f32>,
        rows: usize,
        cols: usize,
    },
}

impl LinearWeight {
    pub fn rows(&self) -> usize {
        match self {
            LinearWeight::Ternary(m) => m.rows,
            LinearWeight::Int8(m) => m.shape.first().copied().unwrap_or(0),
            LinearWeight::F32 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Ternary(m) => m.cols,
            LinearWeight::Int8(m) => m.shape.get(1).copied().unwrap_or(0),
            LinearWeight::F32 { cols, .. } => *cols,
        }
    }

    pub fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matvec(x, out),
            LinearWeight::Int8(m) => m.matvec(x, out),
            LinearWeight::F32 { data, rows, cols } => {
                assert_eq!(x.len(), *cols, "LinearWeight::F32 matvec input length mismatch");
                assert_eq!(out.len(), *rows, "LinearWeight::F32 matvec output length mismatch");
                for (r, out_val) in out.iter_mut().enumerate() {
                    let row = &data[r * *cols..(r + 1) * *cols];
                    let mut acc = 0.0f32;
                    for c in 0..*cols {
                        acc += row[c] * x[c];
                    }
                    *out_val = acc;
                }
            }
        }
    }

    pub fn matmul_batch(&self, x: &[f32], t: usize, out: &mut [f32]) {
        match self {
            LinearWeight::Ternary(m) => m.matmul_batch(x, t, out),
            LinearWeight::Int8(m) => m.matmul_batch(x, t, out),
            LinearWeight::F32 { rows, cols, .. } => {
                assert_eq!(x.len(), t * *cols, "LinearWeight::F32 matmul_batch input mismatch");
                assert_eq!(out.len(), t * *rows, "LinearWeight::F32 matmul_batch output mismatch");
                if t == 0 || *rows == 0 {
                    return;
                }
                if *cols == 0 {
                    out.fill(0.0);
                    return;
                }
                if t >= 4 {
                    out.par_chunks_exact_mut(*rows)
                        .zip(x.par_chunks_exact(*cols))
                        .for_each(|(out_row, x_row)| {
                            self.matvec(x_row, out_row);
                        });
                } else {
                    for frame in 0..t {
                        let x_row = &x[frame * *cols..(frame + 1) * *cols];
                        let out_row = &mut out[frame * *rows..(frame + 1) * *rows];
                        self.matvec(x_row, out_row);
                    }
                }
            }
        }
    }

    /// Computes batched linear projection `x @ W^T + bias` returning `[t, rows]`.
    pub fn linear_batch(&self, x: &[f32], bias: Option<&[f32]>, t: usize) -> Vec<f32> {
        let rows = self.rows();
        let mut out = vec![0.0f32; t * rows];
        self.matmul_batch(x, t, &mut out);
        if let Some(b) = bias {
            assert_eq!(b.len(), rows, "LinearWeight::linear_batch bias length mismatch");
            if rows > 0 {
                for frame in out.chunks_exact_mut(rows) {
                    for (o, &bi) in frame.iter_mut().zip(b.iter()) {
                        *o += bi;
                    }
                }
            }
        }
        out
    }
}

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

        let spec_json = meta
            .get("spec")
            .ok_or(HaasError::MissingMetadata("spec"))?;
        let specs: HashMap<String, TensorSpec> = serde_json::from_str(spec_json)?;

        let st = SafeTensors::deserialize(bytes)?;
        let base_ptr = bytes.as_ptr() as usize;
        let mut tensors = HashMap::with_capacity(st.len());
        for (name, view) in st.iter() {
            let data = view.data();
            let start = (data.as_ptr() as usize).checked_sub(base_ptr).ok_or_else(|| {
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
        Ok(hex == HAAS_SAFETENSORS_SHA256)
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
    /// and `ternary`-spec tensors.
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

    /// Loads a 2D linear layer weight while keeping ternary and int8 weights compressed.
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
                    Ok(LinearWeight::Ternary(TernaryMatrix {
                        packed: raw[..needed].to_vec(),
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

    fn read_scales(
        &self,
        name: &str,
        numel: usize,
        width: usize,
    ) -> Result<Vec<f32>, HaasError> {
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

fn dequantize_ternary_arbitrary(packed: &[u8], scales: &[f32], width: usize, out: &mut [f32]) {
    for (idx, dst) in out.iter_mut().enumerate() {
        let trit = TERNARY_LUT[packed[idx / TRITS_PER_BYTE] as usize][idx % TRITS_PER_BYTE];
        *dst = (trit as f32) * scales[idx / width];
    }
}

#[inline]
fn unpack_32_scaled(packed: &[u8], flat0: usize, scale: f32, w_buf: &mut [f32; 32]) {
    let mut byte_idx = flat0 / TRITS_PER_BYTE;
    let rem = flat0 % TRITS_PER_BYTE;
    let mut i = 0usize;

    if rem != 0 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        for k in rem..TRITS_PER_BYTE {
            w_buf[i] = (trits[k] as f32) * scale;
            i += 1;
        }
        byte_idx += 1;
    }

    while i + TRITS_PER_BYTE <= 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        w_buf[i] = (trits[0] as f32) * scale;
        w_buf[i + 1] = (trits[1] as f32) * scale;
        w_buf[i + 2] = (trits[2] as f32) * scale;
        w_buf[i + 3] = (trits[3] as f32) * scale;
        w_buf[i + 4] = (trits[4] as f32) * scale;
        i += TRITS_PER_BYTE;
        byte_idx += 1;
    }

    if i < 32 {
        let trits = &TERNARY_LUT[packed[byte_idx] as usize];
        let mut k = 0usize;
        while i < 32 {
            w_buf[i] = (trits[k] as f32) * scale;
            i += 1;
            k += 1;
        }
    }
}

#[inline]
fn dot32_frames_scalar(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    for (f, dst) in acc.iter_mut().enumerate() {
        let xr = &x[f * cols + c0..f * cols + c0 + 32];
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for k in (0..32).step_by(4) {
            s0 += w[k] * xr[k];
            s1 += w[k + 1] * xr[k + 1];
            s2 += w[k + 2] * xr[k + 2];
            s3 += w[k + 3] * xr[k + 3];
        }
        *dst += (s0 + s1) + (s2 + s3);
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot32_frames_avx2(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    use std::arch::x86_64::*;

    let wp = w.as_ptr();
    let w0 = _mm256_loadu_ps(wp);
    let w1 = _mm256_loadu_ps(wp.add(8));
    let w2 = _mm256_loadu_ps(wp.add(16));
    let w3 = _mm256_loadu_ps(wp.add(24));

    let x_base = x.as_ptr().add(c0);
    for (f, dst) in acc.iter_mut().enumerate() {
        let xp = x_base.add(f * cols);
        let a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
        let a1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
        let a0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(16)), a0);
        let a1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(24)), a1);
        let sum = _mm256_add_ps(a0, a1);
        let hi = _mm256_extractf128_ps(sum, 1);
        let lo = _mm256_castps256_ps128(sum);
        let s4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s4);
        let s2 = _mm_add_ps(s4, shuf);
        let shuf2 = _mm_movehl_ps(shuf, s2);
        let s1 = _mm_add_ss(s2, shuf2);
        *dst += _mm_cvtss_f32(s1);
    }
}

#[cfg(all(feature = "simd", target_arch = "aarch64"))]
#[target_feature(enable = "neon")]
unsafe fn dot32_frames_neon(w: &[f32; 32], x: &[f32], cols: usize, c0: usize, acc: &mut [f32]) {
    use std::arch::aarch64::*;

    let wp = w.as_ptr();
    let w0 = vld1q_f32(wp);
    let w1 = vld1q_f32(wp.add(4));
    let w2 = vld1q_f32(wp.add(8));
    let w3 = vld1q_f32(wp.add(12));
    let w4 = vld1q_f32(wp.add(16));
    let w5 = vld1q_f32(wp.add(20));
    let w6 = vld1q_f32(wp.add(24));
    let w7 = vld1q_f32(wp.add(28));

    let x_base = x.as_ptr().add(c0);
    for (f, dst) in acc.iter_mut().enumerate() {
        let xp = x_base.add(f * cols);
        let mut a0 = vmulq_f32(w0, vld1q_f32(xp));
        let mut a1 = vmulq_f32(w1, vld1q_f32(xp.add(4)));
        a0 = vfmaq_f32(a0, w2, vld1q_f32(xp.add(8)));
        a1 = vfmaq_f32(a1, w3, vld1q_f32(xp.add(12)));
        a0 = vfmaq_f32(a0, w4, vld1q_f32(xp.add(16)));
        a1 = vfmaq_f32(a1, w5, vld1q_f32(xp.add(20)));
        a0 = vfmaq_f32(a0, w6, vld1q_f32(xp.add(24)));
        a1 = vfmaq_f32(a1, w7, vld1q_f32(xp.add(28)));
        *dst += vaddvq_f32(vaddq_f32(a0, a1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::pack_ternary;
    use safetensors::tensor::TensorView;

    fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn ternary_matvec_non_multiple_of_5_matches_dequant() {
        let rows = 4;
        let cols = 7; // not divisible by 5
        let group_width = 7;
        let trits: Vec<i8> = (0..rows * cols).map(|i| ((i * 2 + 1) % 3) as i8 - 1).collect();
        let scales = vec![0.5, -0.25, 1.25, 0.75];
        let packed = pack_ternary(&trits);
        let mat = TernaryMatrix {
            packed,
            scales,
            group_width,
            rows,
            cols,
        };

        let x: Vec<f32> = (0..cols).map(|c| (c as f32) * 0.4 - 1.1).collect();
        let dense = mat.dequantize_f32();
        let mut expected = vec![0.0f32; rows];
        for r in 0..rows {
            expected[r] = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
        }

        let mut actual = vec![0.0f32; rows];
        mat.matvec(&x, &mut actual);
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5, "mismatch {a} vs {e}");
        }
    }

    #[test]
    fn safetensors_from_bytes_loads_ternary_int8_f32_and_vocab() {
        let t_rows = 3;
        let t_cols = 5;
        let t_trits: Vec<i8> = vec![
            1, 0, -1, 1, -1,
            -1, -1, 0, 1, 0,
            0, 1, 1, -1, 1,
        ];
        let t_packed = pack_ternary(&t_trits);
        let t_scales_bytes = f32_to_le_bytes(&[0.5, 1.0, 2.0]);

        let i8_data: Vec<u8> = vec![2i8, -3, 4, -1].into_iter().map(|v| v as u8).collect();
        let i8_scales_bytes = f32_to_le_bytes(&[0.25, 0.5]);

        let bias_bytes = f32_to_le_bytes(&[0.1, 0.2, 0.3]);
        let vocab_raw = b"\x0a\x03\x0a\x01a".to_vec();

        let spec_str = r#"{"fc.weight":["ternary",5,[3,5]],"proj.weight":["int8",2,[2,2]]}"#;
        let mut meta = HashMap::new();
        meta.insert("format".to_string(), FORMAT.to_string());
        meta.insert("spec".to_string(), spec_str.to_string());

        let tensors = vec![
            ("fc.weight", TensorView::new(Dtype::U8, vec![t_packed.len()], &t_packed).unwrap()),
            ("fc.weight_scale", TensorView::new(Dtype::F32, vec![3], &t_scales_bytes).unwrap()),
            ("proj.weight", TensorView::new(Dtype::I8, vec![2, 2], &i8_data).unwrap()),
            ("proj.weight_scale", TensorView::new(Dtype::F32, vec![2], &i8_scales_bytes).unwrap()),
            ("fc.bias", TensorView::new(Dtype::F32, vec![3], &bias_bytes).unwrap()),
            ("vocab", TensorView::new(Dtype::U8, vec![vocab_raw.len()], &vocab_raw).unwrap()),
        ];
        let raw_file = safetensors::serialize(tensors, &Some(meta)).unwrap();

        let weights = HaasWeights::from_bytes(&raw_file).unwrap();
        assert!(weights.has_tensor("fc.weight"));
        assert!(!weights.has_tensor("nonexistent"));
        assert_eq!(weights.vocab_bytes().unwrap(), vocab_raw.as_slice());
        assert_eq!(weights.get_shape("fc.weight").unwrap(), vec![t_rows, t_cols]);

        let linear = weights.get_linear("fc.weight").unwrap();
        assert!(matches!(linear, LinearWeight::Ternary(_)));
        let bias = weights.get_f32("fc.bias").unwrap();
        let x: Vec<f32> = (0..5 * t_cols).map(|i| (i as f32) * 0.1).collect();
        let y = linear.linear_batch(&x, Some(&bias), 5);
        assert_eq!(y.len(), 5 * t_rows);

        let proj_f32 = weights.get_f32("proj.weight").unwrap();
        assert_eq!(proj_f32, vec![0.5, -0.75, 2.0, -0.5]);
    }
}
