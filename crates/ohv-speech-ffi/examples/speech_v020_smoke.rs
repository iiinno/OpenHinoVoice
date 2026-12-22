//! Real `speech.cpp` v0.20.0 (C API 4.8) GGUF inference smoke test for `Haas-ja-v1.5`.
//!
//! Usage:
//!   speech_v020_smoke <libspeech_path> <model_gguf_path> <pcm16_wav_path>

use std::env;
use std::fs;
use std::path::Path;
use std::time::Instant;

use ohv_speech_ffi::{LoadParams, SpeechLibrary, TranscribeOptions};

fn read_pcm16_wav(path: &Path) -> Result<(Vec<f32>, u32), String> {
    let data = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("invalid RIFF/WAVE header".to_string());
    }
    let mut pos = 12usize;
    let mut channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits_per_sample = 16u16;
    let mut pcm_bytes: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let sz_bytes = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let chunk_size = u32::from_le_bytes(sz_bytes) as usize;
        let start = pos + 8;
        let end = start.saturating_add(chunk_size).min(data.len());
        if chunk_id == b"fmt " && end - start >= 16 {
            let audio_format = u16::from_le_bytes([data[start], data[start + 1]]);
            if audio_format != 1 {
                return Err(format!("expected PCM16 format=1, got {audio_format}"));
            }
            channels = u16::from_le_bytes([data[start + 2], data[start + 3]]);
            sample_rate = u32::from_le_bytes([
                data[start + 4],
                data[start + 5],
                data[start + 6],
                data[start + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([data[start + 14], data[start + 15]]);
        } else if chunk_id == b"data" {
            pcm_bytes = Some(&data[start..end]);
        }
        pos = start + chunk_size + (chunk_size & 1);
    }

    if bits_per_sample != 16 {
        return Err(format!("expected 16-bit PCM, got {bits_per_sample}-bit"));
    }
    let raw = pcm_bytes.ok_or_else(|| "missing WAV data chunk".to_string())?;
    let ch = usize::from(channels.max(1));
    let mut samples = Vec::with_capacity(raw.len() / (2 * ch));
    for frame in raw.chunks_exact(2 * ch) {
        let mut sum = 0.0f32;
        for c in 0..ch {
            let s = i16::from_le_bytes([frame[2 * c], frame[2 * c + 1]]);
            sum += f32::from(s) / 32768.0;
        }
        samples.push(sum / ch as f32);
    }
    Ok((samples, sample_rate))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!(
            "Usage: {} <libspeech_path> <model_gguf_path> <pcm16_wav_path>",
            args[0]
        );
        std::process::exit(2);
    }
    let lib_path = Path::new(&args[1]);
    let model_path = Path::new(&args[2]);
    let wav_path = Path::new(&args[3]);

    let lib = SpeechLibrary::try_load(Some(lib_path))?;
    let (major, minor) = lib.api_version();
    println!(
        "Loaded speech.cpp {} (API {}.{}) from {}",
        lib.version(),
        major,
        minor,
        lib.loaded_path().display()
    );
    assert_eq!(major, 4, "expected C API major 4");
    assert!(
        minor >= 8,
        "expected C API minor >= 8 for v0.20.0, got {minor}"
    );

    let t_load = Instant::now();
    let model = lib.load_model(
        model_path,
        &LoadParams {
            device: "cpu".to_string(),
            threads: 4,
            warmup: false,
        },
    )?;
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let caps = model.capabilities();
    println!(
        "Model loaded in {load_ms:.1} ms: name={:?} arch={:?} sr={} caps={caps:?}",
        model.info().name,
        model.info().architecture,
        model.info().sample_rate
    );
    assert!(
        caps.supports_transcript_mode,
        "Haas-ja-v1.5 must declare transcript_mode"
    );
    assert!(
        caps.supports_chunk_size_ms,
        "Haas-ja-v1.5 must declare chunk_size_ms"
    );
    assert!(
        caps.supports_right_context_ms,
        "Haas-ja-v1.5 must declare right_context_ms"
    );
    assert!(caps.supports_voice, "Haas-ja-v1.5 must declare voice");

    let (pcm, sr) = read_pcm16_wav(wav_path)?;
    let audio_sec = pcm.len() as f64 / f64::from(sr);
    println!(
        "Audio: {} samples @ {} Hz ({audio_sec:.2} s)",
        pcm.len(),
        sr
    );

    let cases: [(&str, TranscribeOptions); 3] = [
        (
            "verbatim",
            TranscribeOptions {
                transcript_mode: Some("verbatim".to_string()),
                ..Default::default()
            },
        ),
        (
            "intended",
            TranscribeOptions {
                transcript_mode: Some("intended".to_string()),
                ..Default::default()
            },
        ),
        (
            "stream_160_640",
            TranscribeOptions {
                transcript_mode: Some("verbatim".to_string()),
                chunk_size_ms: Some(160),
                right_context_ms: Some(640),
                ..Default::default()
            },
        ),
    ];

    for (label, opts) in &cases {
        let t0 = Instant::now();
        let res = model.transcribe(&pcm, sr, opts)?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        let rtfx = audio_sec / elapsed_s.max(1e-6);
        println!(
            "[{label}] {:.1} ms (RTFx {rtfx:.2}x) stop={:?}: {}",
            elapsed_s * 1000.0,
            res.stop_reason,
            res.text
        );
        assert!(
            !res.text.trim().is_empty(),
            "[{label}] expected non-empty transcription"
        );
    }

    Ok(())
}
