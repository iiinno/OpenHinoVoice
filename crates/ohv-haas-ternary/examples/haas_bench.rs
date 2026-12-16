//! Standalone benchmark & real-inference verification binary for `ohv-haas-ternary`.
//!
//! Usage:
//!   cargo run --release -p ohv-haas-ternary --example haas_bench -- \
//!     /content/haas-ja-ternary.safetensors /content/test_ja_short.wav /content/test_ja_long.wav

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use ohv_haas_ternary::HaasTernaryEngine;

fn read_wav_pcm16_mono_f32(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(|e| format!("open {}: {e}", path.display()))?
        .read_to_end(&mut bytes)
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{}: not a RIFF WAVE file", path.display()));
    }
    let mut pos = 12usize;
    let mut sample_rate = 16_000u32;
    let mut channels = 1u16;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let chunk_start = pos + 8;
        let chunk_end = (chunk_start + sz).min(bytes.len());
        if id == b"fmt " && chunk_end - chunk_start >= 16 {
            channels = u16::from_le_bytes([bytes[chunk_start + 2], bytes[chunk_start + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[chunk_start + 4],
                bytes[chunk_start + 5],
                bytes[chunk_start + 6],
                bytes[chunk_start + 7],
            ]);
            bits_per_sample =
                u16::from_le_bytes([bytes[chunk_start + 14], bytes[chunk_start + 15]]);
        } else if id == b"data" {
            data_slice = Some(&bytes[chunk_start..chunk_end]);
        }
        pos = chunk_start + sz + (sz & 1);
    }
    let raw = data_slice.ok_or_else(|| format!("{}: missing data chunk", path.display()))?;
    if bits_per_sample != 16 {
        return Err(format!("expected 16-bit PCM, got {bits_per_sample}-bit"));
    }
    let ch = channels.max(1) as usize;
    let mut out = Vec::with_capacity(raw.len() / (2 * ch));
    for frame in raw.chunks_exact(2 * ch) {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
            acc += (s as f32) / 32768.0;
        }
        out.push(acc / ch as f32);
    }
    Ok((out, sample_rate))
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: haas_bench <model.safetensors> <wav1> [wav2 ...]");
        std::process::exit(2);
    }
    let model_path = Path::new(&args[1]);
    let t_load = Instant::now();
    let engine = HaasTernaryEngine::load(model_path).expect("failed to load HaasTernaryEngine");
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RUST_LOAD_MS={:.2} VOCAB={} MMAP_BYTES={}",
        load_ms,
        engine.stats().vocab_size,
        engine.stats().mmap_bytes
    );

    for wav_arg in &args[2..] {
        let wav_path = Path::new(wav_arg);
        let (pcm, sr) = read_wav_pcm16_mono_f32(wav_path).expect("failed to read wav");
        assert_eq!(sr, 16_000, "expected 16kHz wav");
        // Stage breakdown on warmup run
        let t_fe = Instant::now();
        let mut scratch = engine.frontend().new_scratchpad(pcm.len().max(480));
        let mel = engine.frontend().extract(&pcm, &mut scratch);
        let fe_ms = t_fe.elapsed().as_secs_f64() * 1000.0;

        let t_enc = Instant::now();
        let (enc_proj, out_len) = engine.encoder().encode_mel_features(&mel).expect("encode failed");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let tokens = engine.decoder().decode_greedy(&enc_proj, out_len);
        let _ = engine.tokenizer().decode(&tokens);
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        // 3 timed end-to-end runs
        let res = engine.transcribe(&pcm).expect("transcribe failed");
        let mut times = Vec::with_capacity(3);
        for _ in 0..3 {
            let r = engine.transcribe(&pcm).expect("transcribe failed");
            times.push(r.elapsed_ms);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median_ms = times[1];
        let rtf = (median_ms / 1000.0) / res.audio_duration_secs;
        println!(
            "WAV={} DUR={:.2}s FE_MS={:.1} ENC_MS={:.1} DEC_MS={:.1} MEDIAN_MS={:.2} RTF={:.4} TOKENS={} TEXT={}",
            wav_arg,
            res.audio_duration_secs,
            fe_ms,
            enc_ms,
            dec_ms,
            median_ms,
            rtf,
            res.token_ids.len(),
            res.text
        );
    }
}
