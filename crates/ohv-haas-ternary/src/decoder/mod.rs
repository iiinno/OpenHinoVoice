//! 2-layer Kimi Delta Attention (KDA) linear-RNN Predictor + TDT Joint + Greedy
//! Duration-Skip Decoder matching `StudioYebisu-ship-it/Haas-ja-v1.0-Ternary` and
//! `Haas-ja-v1.5-Ternary-4bit` (`haas.py`).

mod kda;
mod matvec;
mod ops;
#[cfg(test)]
mod tests;

pub use kda::{kda_step_math, kda_step_math_into};
pub use ops::{
    l2_normalize_in_place, layer_norm, layer_norm_into, rms_norm_in_place, sigmoid, silu, softplus,
};

use crate::tokenizer::{BLANK_ID, VOCAB_SIZE};
use crate::weights::{HaasWeights, LinearWeight};
use crate::HaasError;
use kda::KdaLayer;
use matvec::linear_matvec_into;

/// Transcription style selector for Haas-ja-v1.5 models carrying `mode_tags.prednet_term`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptMode {
    /// Faithful verbatim transcript (default; supported by both v1.0 and v1.5).
    #[default]
    Verbatim,
    /// Intended / disfluency-cleaned transcript (requires v1.5 `mode_tags.prednet_term`).
    Intended,
}

impl TranscriptMode {
    /// Returns the canonical lowercase mode identifier (`"verbatim"` or `"intended"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Verbatim => "verbatim",
            Self::Intended => "intended",
        }
    }

    /// Parses a mode name case-insensitively after trimming surrounding ASCII/Unicode whitespace.
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "verbatim" => Some(Self::Verbatim),
            "intended" => Some(Self::Intended),
            _ => None,
        }
    }
}

/// Number of KDA recurrent predictor layers in `Haas-ja-v1.0-Ternary`.
pub const KDA_NUM_LAYERS: usize = 2;
/// Number of attention heads per KDA layer.
pub const KDA_NUM_HEADS: usize = 5;
/// Dimension per KDA attention head.
pub const KDA_HEAD_DIM: usize = 64;
/// Total Q / K / V projection dimension (`5 * 64 = 320`).
pub const KDA_PROJ_DIM: usize = KDA_NUM_HEADS * KDA_HEAD_DIM;
/// Concatenated `[Q, K, V]` channel count (`3 * 320 = 960`).
pub const KDA_QKV_DIM: usize = KDA_PROJ_DIM * 3;
/// Causal depthwise Conv1d kernel width.
pub const KDA_CONV_WIDTH: usize = 4;
/// Number of past Conv1d history steps retained per channel (`width - 1 = 3`).
pub const KDA_HIST_LEN: usize = KDA_CONV_WIDTH - 1;
/// Query scaling factor (`1 / sqrt(64) = 0.125`).
pub const KDA_Q_SCALE: f32 = 0.125;
/// Number of TDT duration classes (`0..=4`).
pub const TDT_NUM_DURATIONS: usize = 5;
/// Maximum non-blank symbols emitted per single encoder frame before forcing advance.
pub const MAX_SYMBOLS_PER_FRAME: usize = 10;

pub const LAYER_NORM_EPS: f32 = 1e-5;
pub const RMS_NORM_EPS: f32 = 1e-5;
pub const L2_NORM_EPS: f32 = 1e-6;

/// Per-layer recurrent state for one KDA block.
#[derive(Debug, Clone)]
pub struct KdaLayerState {
    /// Causal depthwise Conv1d history `[qkv_dim, 3]` (oldest -> newest).
    pub hist: Vec<f32>,
    /// Linear-RNN associative memory `[num_heads, head_dim, head_dim]` indexed `[head, k_dim, v_dim]`.
    pub memory: Vec<f32>,
}

impl KdaLayerState {
    pub fn new() -> Self {
        Self::with_dims(KDA_QKV_DIM, KDA_NUM_HEADS, KDA_HEAD_DIM)
    }

    pub fn with_dims(qkv_dim: usize, num_heads: usize, head_dim: usize) -> Self {
        Self {
            hist: vec![0.0f32; qkv_dim * KDA_HIST_LEN],
            memory: vec![0.0f32; num_heads * head_dim * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.memory.fill(0.0);
    }
}

impl Default for KdaLayerState {
    fn default() -> Self {
        Self::new()
    }
}

/// Full recurrent state across all KDA predictor layers.
#[derive(Debug, Clone)]
pub struct KdaState {
    pub layers: Vec<KdaLayerState>,
}

impl KdaState {
    pub fn new() -> Self {
        Self::with_layers(KDA_NUM_LAYERS, KDA_QKV_DIM, KDA_NUM_HEADS, KDA_HEAD_DIM)
    }

    pub fn with_layers(
        num_layers: usize,
        qkv_dim: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| KdaLayerState::with_dims(qkv_dim, num_heads, head_dim))
                .collect(),
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.reset();
        }
    }
}

impl Default for KdaState {
    fn default() -> Self {
        Self::new()
    }
}

/// Pre-allocated scratch buffers for zero-allocation KDA predictor + TDT greedy decoding.
#[derive(Debug, Clone)]
pub struct DecoderScratch {
    state: KdaState,
    x: Vec<f32>,
    h: Vec<f32>,
    qkv: Vec<f32>,
    qkv_conv: Vec<f32>,
    f_mid: Vec<f32>,
    f: Vec<f32>,
    beta: Vec<f32>,
    y: Vec<f32>,
    g_mid: Vec<f32>,
    gate: Vec<f32>,
    layer_out: Vec<f32>,
    normed: Vec<f32>,
    pred: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    pred_v: Vec<f32>,
    err: Vec<f32>,
}

impl DecoderScratch {
    pub fn for_decoder(decoder: &HaasDecoder) -> Self {
        let max_proj = decoder
            .layers
            .iter()
            .map(|l| l.num_heads * l.head_dim)
            .max()
            .unwrap_or(KDA_PROJ_DIM);
        let max_qkv = max_proj * 3;
        let max_heads = decoder
            .layers
            .iter()
            .map(|l| l.num_heads)
            .max()
            .unwrap_or(KDA_NUM_HEADS);
        let max_head_dim = decoder
            .layers
            .iter()
            .map(|l| l.head_dim)
            .max()
            .unwrap_or(KDA_HEAD_DIM);
        let max_f_mid = decoder
            .layers
            .iter()
            .map(|l| l.f_proj_0.rows())
            .max()
            .unwrap_or(0);
        let max_g_mid = decoder
            .layers
            .iter()
            .map(|l| l.g_proj_0.rows())
            .max()
            .unwrap_or(0);

        Self {
            state: decoder.new_state(),
            x: vec![0.0f32; decoder.d_pred],
            h: vec![0.0f32; decoder.d_pred],
            qkv: vec![0.0f32; max_qkv],
            qkv_conv: vec![0.0f32; max_qkv],
            f_mid: vec![0.0f32; max_f_mid],
            f: vec![0.0f32; max_proj],
            beta: vec![0.0f32; max_heads],
            y: vec![0.0f32; max_proj],
            g_mid: vec![0.0f32; max_g_mid],
            gate: vec![0.0f32; max_proj],
            layer_out: vec![0.0f32; decoder.d_pred],
            normed: vec![0.0f32; decoder.d_pred],
            pred: vec![0.0f32; decoder.joint_dim],
            hidden: vec![0.0f32; decoder.joint_dim],
            logits: vec![0.0f32; decoder.joint_out.rows()],
            q_norm: vec![0.0f32; max_head_dim],
            k_norm: vec![0.0f32; max_head_dim],
            pred_v: vec![0.0f32; max_head_dim],
            err: vec![0.0f32; max_head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.state.reset();
    }
}

fn get_f32_any(weights: &HaasWeights, candidates: &[&str]) -> Result<Vec<f32>, HaasError> {
    for &key in candidates {
        if weights.has_tensor(key) {
            return weights.get_f32(key);
        }
    }
    Err(HaasError::MissingTensor(candidates.join(" | ")))
}

fn get_f32_opt_any(weights: &HaasWeights, candidates: &[&str]) -> Option<Vec<f32>> {
    for &key in candidates {
        if let Some(v) = weights.get_f32_opt(key) {
            return Some(v);
        }
    }
    None
}

/// Complete 2-layer KDA linear-RNN Predictor + TDT Joint + Greedy Decoder.
pub struct HaasDecoder {
    embed: Vec<f32>,
    embed_vocab: usize,
    d_pred: usize,
    mode_tag_intended: Option<Vec<f32>>,
    layers: Vec<KdaLayer>,
    final_norm_weight: Vec<f32>,
    final_norm_bias: Option<Vec<f32>>,
    joint_pred: LinearWeight,
    joint_pred_bias: Option<Vec<f32>>,
    joint_out: LinearWeight,
    joint_out_bias: Option<Vec<f32>>,
    joint_dim: usize,
}

impl HaasDecoder {
    /// Loads the 2-layer KDA predictor and TDT joint network from `HaasWeights`.
    pub fn load(weights: &HaasWeights) -> Result<Self, HaasError> {
        let embed_shape = weights.get_shape("decoder.prediction.embed.weight")?;
        if embed_shape.len() != 2 {
            return Err(HaasError::ShapeMismatch(format!(
                "decoder.prediction.embed.weight must be 2D, got {embed_shape:?}"
            )));
        }
        let embed_vocab = embed_shape[0];
        let d_pred = embed_shape[1];
        if embed_vocab <= BLANK_ID {
            return Err(HaasError::ShapeMismatch(format!(
                "embed vocab size {embed_vocab} must be > BLANK_ID ({BLANK_ID})"
            )));
        }
        let embed = weights.get_f32("decoder.prediction.embed.weight")?;
        if embed.len() != embed_vocab * d_pred {
            return Err(HaasError::ShapeMismatch(format!(
                "decoder.prediction.embed.weight len {}, expected {}",
                embed.len(),
                embed_vocab * d_pred
            )));
        }

        let mode_tag_intended = weights.mode_tag_intended()?;
        if let Some(ref tag) = mode_tag_intended {
            if tag.len() != d_pred {
                return Err(HaasError::ShapeMismatch(format!(
                    "mode_tags.prednet_term len {}, expected d_pred ({d_pred})",
                    tag.len()
                )));
            }
        }

        let mut layers = Vec::with_capacity(KDA_NUM_LAYERS);
        for i in 0..KDA_NUM_LAYERS {
            layers.push(KdaLayer::load(weights, i)?);
        }

        let final_norm_weight = get_f32_any(
            weights,
            &[
                "decoder.prediction.dec_rnn.final_norm.weight",
                "decoder.prediction.final_norm.weight",
                "decoder.prediction.norm.weight",
            ],
        )?;
        let final_norm_bias = get_f32_opt_any(
            weights,
            &[
                "decoder.prediction.dec_rnn.final_norm.bias",
                "decoder.prediction.final_norm.bias",
                "decoder.prediction.norm.bias",
            ],
        );

        let joint_pred = weights.get_linear("joint.pred.weight")?;
        let joint_pred_bias = weights.get_f32_opt("joint.pred.bias");
        let joint_dim = joint_pred.rows();

        let joint_out = weights.get_linear("joint.joint_net.2.weight")?;
        let joint_out_bias = weights.get_f32_opt("joint.joint_net.2.bias");

        let min_joint_out = (VOCAB_SIZE + 1) + TDT_NUM_DURATIONS;
        if joint_out.rows() < min_joint_out {
            return Err(HaasError::ShapeMismatch(format!(
                "joint.joint_net.2.weight rows {}, expected at least {min_joint_out}",
                joint_out.rows()
            )));
        }

        Ok(Self {
            embed,
            embed_vocab,
            d_pred,
            mode_tag_intended,
            layers,
            final_norm_weight,
            final_norm_bias,
            joint_pred,
            joint_pred_bias,
            joint_out,
            joint_out_bias,
            joint_dim,
        })
    }

    pub fn d_pred(&self) -> usize {
        self.d_pred
    }

    pub fn joint_dim(&self) -> usize {
        self.joint_dim
    }

    /// Returns `true` when the loaded archive carries `mode_tags.prednet_term` for
    /// [`TranscriptMode::Intended`].
    pub fn supports_intended_mode(&self) -> bool {
        self.mode_tag_intended.is_some()
    }

    fn resolve_mode_tag(&self, mode: TranscriptMode) -> Result<Option<&[f32]>, HaasError> {
        match mode {
            TranscriptMode::Verbatim => Ok(None),
            TranscriptMode::Intended => match self.mode_tag_intended.as_deref() {
                Some(tag) => Ok(Some(tag)),
                None => Err(HaasError::InferenceError(
                    "model archive does not carry mode_tags.prednet_term".into(),
                )),
            },
        }
    }

    /// Creates a fresh zero-initialized `KdaState` matching this decoder's layer geometry.
    pub fn new_state(&self) -> KdaState {
        let layers = self
            .layers
            .iter()
            .map(|l| {
                KdaLayerState::with_dims(l.num_heads * l.head_dim * 3, l.num_heads, l.head_dim)
            })
            .collect();
        KdaState { layers }
    }

    /// Creates a reusable zero-allocation scratchpad for `decode_greedy_with_scratch`.
    pub fn new_scratch(&self) -> DecoderScratch {
        DecoderScratch::for_decoder(self)
    }

    /// Resets `scratch` and runs the initial `BLANK_ID` predictor step for chunked streaming.
    pub fn init_stream_scratch(
        &self,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<(), HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        scratch.reset();
        self.step_predictor_into(BLANK_ID, mode_tag, scratch);
        Ok(())
    }

    fn step_predictor_into(
        &self,
        token_id: usize,
        mode_tag: Option<&[f32]>,
        scratch: &mut DecoderScratch,
    ) {
        let clamped_id = token_id.min(self.embed_vocab - 1);
        scratch
            .x
            .copy_from_slice(&self.embed[clamped_id * self.d_pred..(clamped_id + 1) * self.d_pred]);
        if let Some(tag) = mode_tag {
            for (xi, &ti) in scratch.x.iter_mut().zip(tag.iter()) {
                *xi += ti;
            }
        }

        for (layer, layer_state) in self.layers.iter().zip(scratch.state.layers.iter_mut()) {
            layer.step_with_scratch(
                &mut scratch.x,
                layer_state,
                &mut scratch.h,
                &mut scratch.qkv,
                &mut scratch.qkv_conv,
                &mut scratch.f_mid,
                &mut scratch.f,
                &mut scratch.beta,
                &mut scratch.y,
                &mut scratch.g_mid,
                &mut scratch.gate,
                &mut scratch.layer_out,
                &mut scratch.q_norm,
                &mut scratch.k_norm,
                &mut scratch.pred_v,
                &mut scratch.err,
            );
        }

        layer_norm_into(
            &scratch.x,
            &self.final_norm_weight,
            self.final_norm_bias.as_deref(),
            LAYER_NORM_EPS,
            &mut scratch.normed,
        );
        linear_matvec_into(
            &self.joint_pred,
            self.joint_pred_bias.as_deref(),
            &scratch.normed,
            &mut scratch.pred,
        );
    }

    /// Advances the 2-layer KDA predictor by one token (in [`TranscriptMode::Verbatim`])
    /// and projects into the joint space.
    pub fn step_predictor(&self, token_id: usize, state: &mut KdaState) -> Vec<f32> {
        let mut scratch = self.new_scratch();
        std::mem::swap(&mut scratch.state, state);
        self.step_predictor_into(token_id, None, &mut scratch);
        std::mem::swap(&mut scratch.state, state);
        scratch.pred
    }

    /// Advances the 2-layer KDA predictor by one token with an explicit [`TranscriptMode`].
    pub fn step_predictor_with_mode(
        &self,
        token_id: usize,
        mode: TranscriptMode,
        state: &mut KdaState,
    ) -> Result<Vec<f32>, HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        let mut scratch = self.new_scratch();
        std::mem::swap(&mut scratch.state, state);
        self.step_predictor_into(token_id, mode_tag, &mut scratch);
        std::mem::swap(&mut scratch.state, state);
        Ok(scratch.pred)
    }

    fn decode_frames_inner(
        &self,
        enc_proj: &[f32],
        frame_count: usize,
        start_t: usize,
        mode_tag: Option<&[f32]>,
        scratch: &mut DecoderScratch,
    ) -> (Vec<usize>, usize) {
        assert!(
            enc_proj.len() >= frame_count * self.joint_dim,
            "decode_greedy enc_proj len {} < frame_count ({frame_count}) * joint_dim ({})",
            enc_proj.len(),
            self.joint_dim
        );

        let prof = std::env::var_os("OHV_PROFILE").is_some();
        let mut pred_kda_ms = 0.0_f64;
        let mut joint_net_ms = 0.0_f64;
        let mut steps = 0usize;

        let token_vocab_plus_blank = VOCAB_SIZE + 1;
        let mut tokens: Vec<usize> = Vec::with_capacity(frame_count / 2 + 8);

        let mut t = start_t;
        while t < frame_count {
            let enc_t = &enc_proj[t * self.joint_dim..(t + 1) * self.joint_dim];
            let mut emitted_this_frame = 0usize;

            loop {
                steps += 1;
                let (token, dur) = if prof {
                    let s = std::time::Instant::now();
                    for i in 0..self.joint_dim {
                        scratch.hidden[i] = (enc_t[i] + scratch.pred[i]).max(0.0);
                    }
                    linear_matvec_into(
                        &self.joint_out,
                        self.joint_out_bias.as_deref(),
                        &scratch.hidden,
                        &mut scratch.logits,
                    );
                    let token = argmax(&scratch.logits[..token_vocab_plus_blank]);
                    let dur = argmax(&scratch.logits[token_vocab_plus_blank..]);
                    joint_net_ms += s.elapsed().as_secs_f64() * 1e3;
                    (token, dur)
                } else {
                    for i in 0..self.joint_dim {
                        scratch.hidden[i] = (enc_t[i] + scratch.pred[i]).max(0.0);
                    }
                    linear_matvec_into(
                        &self.joint_out,
                        self.joint_out_bias.as_deref(),
                        &scratch.hidden,
                        &mut scratch.logits,
                    );
                    let token = argmax(&scratch.logits[..token_vocab_plus_blank]);
                    let dur = argmax(&scratch.logits[token_vocab_plus_blank..]);
                    (token, dur)
                };

                if token != BLANK_ID {
                    tokens.push(token);
                    if prof {
                        let s = std::time::Instant::now();
                        self.step_predictor_into(token, mode_tag, scratch);
                        pred_kda_ms += s.elapsed().as_secs_f64() * 1e3;
                    } else {
                        self.step_predictor_into(token, mode_tag, scratch);
                    }
                    emitted_this_frame += 1;
                    if dur > 0 || emitted_this_frame >= MAX_SYMBOLS_PER_FRAME {
                        t += dur.max(1);
                        break;
                    }
                } else {
                    t += dur.max(1);
                    break;
                }
            }
        }

        if prof {
            eprintln!(
                "PROF_DEC steps={steps} emits={} pred_kda={pred_kda_ms:.1}ms joint={joint_net_ms:.1}ms",
                tokens.len()
            );
        }

        (tokens, t)
    }

    /// Runs TDT greedy duration-skip decoding (in [`TranscriptMode::Verbatim`]) using a
    /// caller-supplied reusable `DecoderScratch` with zero per-step heap allocations.
    pub fn decode_greedy_with_scratch(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        scratch: &mut DecoderScratch,
    ) -> Vec<usize> {
        if out_len == 0 || enc_proj.is_empty() {
            return Vec::new();
        }
        scratch.reset();
        self.step_predictor_into(BLANK_ID, None, scratch);
        self.decode_frames_inner(enc_proj, out_len, 0, None, scratch)
            .0
    }

    /// Runs TDT greedy duration-skip decoding with an explicit [`TranscriptMode`] and reusable
    /// `DecoderScratch`.
    pub fn decode_greedy_with_mode_and_scratch(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<Vec<usize>, HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        if out_len == 0 || enc_proj.is_empty() {
            return Ok(Vec::new());
        }
        scratch.reset();
        self.step_predictor_into(BLANK_ID, mode_tag, scratch);
        Ok(self
            .decode_frames_inner(enc_proj, out_len, 0, mode_tag, scratch)
            .0)
    }

    /// Decodes one streaming chunk of TDT frames `[chunk_len, joint_dim]` starting at
    /// relative frame index `start_t` while preserving recurrent KDA state inside `scratch`.
    ///
    /// Call [`Self::init_stream_scratch`] once before the first chunk of an utterance.
    /// Returns `(emitted_tokens, carry_t)` where `carry_t = t.saturating_sub(chunk_len)`.
    pub fn decode_chunk_with_mode_and_scratch(
        &self,
        enc_proj: &[f32],
        chunk_len: usize,
        start_t: usize,
        mode: TranscriptMode,
        scratch: &mut DecoderScratch,
    ) -> Result<(Vec<usize>, usize), HaasError> {
        let mode_tag = self.resolve_mode_tag(mode)?;
        if chunk_len == 0 || enc_proj.is_empty() {
            return Ok((Vec::new(), start_t));
        }
        let (tokens, t) = self.decode_frames_inner(enc_proj, chunk_len, start_t, mode_tag, scratch);
        Ok((tokens, t.saturating_sub(chunk_len)))
    }

    /// Runs TDT greedy duration-skip decoding over projected encoder frames `enc_proj`
    /// (`[out_len, joint_dim]`) in [`TranscriptMode::Verbatim`].
    pub fn decode_greedy(&self, enc_proj: &[f32], out_len: usize) -> Vec<usize> {
        if out_len == 0 || enc_proj.is_empty() {
            return Vec::new();
        }
        let mut scratch = self.new_scratch();
        self.decode_greedy_with_scratch(enc_proj, out_len, &mut scratch)
    }

    /// Runs TDT greedy duration-skip decoding over projected encoder frames `enc_proj`
    /// (`[out_len, joint_dim]`) with an explicit [`TranscriptMode`].
    pub fn decode_greedy_with_mode(
        &self,
        enc_proj: &[f32],
        out_len: usize,
        mode: TranscriptMode,
    ) -> Result<Vec<usize>, HaasError> {
        let mut scratch = self.new_scratch();
        self.decode_greedy_with_mode_and_scratch(enc_proj, out_len, mode, &mut scratch)
    }
}

#[inline]
fn argmax(xs: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in xs.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx
}
