//! Standalone benchmark & accuracy gate harness for `ohv-haas-ternary`.
//!
//! Usage:
//!   cargo run --release -p ohv-haas-ternary --example haas_bench -- \
//!     [--iters N] [--json] [--golden-text <expected>] \
//!     <model.safetensors> <wav1> [wav2 ...]

use std::env;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use ohv_haas_ternary::{
    HaasStreamingSession, HaasTernaryEngine, SpeakerVoiceprint, StreamConfig, TranscriptMode,
    SPEAKER_EMBED_DIM,
};
use serde::Serialize;

#[derive(Debug, Clone, Copy, Default)]
struct ProcMem {
    rss_kib: u64,
    peak_rss_hwm_kib: u64,
    rss_anon_kib: u64,
}

#[cfg(target_os = "linux")]
fn parse_status_kib(line: &str, prefix: &str) -> Option<u64> {
    let rest = line.strip_prefix(prefix)?.trim();
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

#[cfg(target_os = "linux")]
fn read_proc_mem() -> ProcMem {
    let Ok(contents) = std::fs::read_to_string("/proc/self/status") else {
        return ProcMem::default();
    };
    let mut mem = ProcMem::default();
    for line in contents.lines() {
        if let Some(val) = parse_status_kib(line, "VmRSS:") {
            mem.rss_kib = val;
        } else if let Some(val) = parse_status_kib(line, "VmHWM:") {
            mem.peak_rss_hwm_kib = val;
        } else if let Some(val) = parse_status_kib(line, "RssAnon:") {
            mem.rss_anon_kib = val;
        }
    }
    mem
}

#[cfg(not(target_os = "linux"))]
fn read_proc_mem() -> ProcMem {
    ProcMem::default()
}

#[derive(Debug)]
struct CliArgs {
    model_path: String,
    wav_paths: Vec<String>,
    iters: usize,
    emit_json: bool,
    streaming: bool,
    v15_smoke: bool,
    golden_text: Option<String>,
}

fn print_usage() {
    eprintln!(
        "Usage: haas_bench [--iters N] [--json] [--streaming] [--v15-smoke] [--golden-text <expected>] <model.safetensors> <wav1> [wav2 ...]"
    );
}

fn parse_cli_args() -> Result<CliArgs, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut iters: usize = 5;
    let mut emit_json = false;
    let mut streaming = false;
    let mut v15_smoke = false;
    let mut golden_text: Option<String> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    let mut after_double_dash = false;

    while i < raw.len() {
        let arg = &raw[i];
        if !after_double_dash {
            if arg == "--" {
                after_double_dash = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                print_usage();
                std::process::exit(0);
            }
            if arg == "--json" {
                emit_json = true;
                i += 1;
                continue;
            }
            if arg == "--streaming" {
                streaming = true;
                i += 1;
                continue;
            }
            if arg == "--v15-smoke" {
                v15_smoke = true;
                i += 1;
                continue;
            }
            if arg == "--iters" {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "--iters requires a positive integer".to_string())?;
                iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value: {val}"))?;
                if iters == 0 {
                    return Err("--iters must be >= 1".to_string());
                }
                i += 2;
                continue;
            }
            if let Some(val) = arg.strip_prefix("--iters=") {
                iters = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --iters value: {val}"))?;
                if iters == 0 {
                    return Err("--iters must be >= 1".to_string());
                }
                i += 1;
                continue;
            }
            if arg == "--golden-text" {
                let val = raw
                    .get(i + 1)
                    .ok_or_else(|| "--golden-text requires a string argument".to_string())?;
                golden_text = Some(val.clone());
                i += 2;
                continue;
            }
            if let Some(val) = arg.strip_prefix("--golden-text=") {
                golden_text = Some(val.to_string());
                i += 1;
                continue;
            }
            if arg.starts_with('-') {
                return Err(format!("unknown flag: {arg}"));
            }
        }
        positional.push(arg.clone());
        i += 1;
    }

    if positional.len() < 2 {
        return Err("expected <model.safetensors> and at least one <wav>".to_string());
    }

    let model_path = positional.remove(0);
    Ok(CliArgs {
        model_path,
        wav_paths: positional,
        iters,
        emit_json,
        streaming,
        v15_smoke,
        golden_text,
    })
}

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

fn percentile_ms(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let idx = ((p * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    sorted[idx]
}

fn median_ms(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    if n & 1 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

#[derive(Serialize)]
struct BenchClipReport {
    wav: String,
    iters: usize,
    model_load_ms: f64,
    rss_before_load_kib: u64,
    rss_after_load_kib: u64,
    peak_rss_hwm_kib: u64,
    rss_anon_kib: u64,
    rss_delta_iters_kib: i64,
    fe_ms: f64,
    enc_ms: f64,
    dec_ms: f64,
    median_ms: f64,
    min_ms: f64,
    p95_ms: f64,
    audio_sec: f64,
    rtf: f64,
    x_realtime: f64,
    threads: usize,
    token_count: usize,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    golden_match: Option<bool>,
}

fn main() {
    let cli = match parse_cli_args() {
        Ok(args) => args,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            std::process::exit(2);
        }
    };

    let mem_before_load = read_proc_mem();
    let model_path = Path::new(&cli.model_path);
    let t_load = Instant::now();
    let mut engine = HaasTernaryEngine::load(model_path).expect("failed to load HaasTernaryEngine");
    let model_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let mem_after_load = read_proc_mem();
    let threads = rayon::current_num_threads();

    println!(
        "RUST_LOAD_MS={:.2} VOCAB={} QUANTIZED_TENSORS={} MMAP_BYTES={} THREADS={} SUPPORTS_INTENDED={} SUPPORTS_SPEAKER={} RSS_BEFORE_LOAD_KIB={} RSS_AFTER_LOAD_KIB={} PEAK_RSS_HWM_KIB={} RSS_ANON_KIB={}",
        model_load_ms,
        engine.stats().vocab_size,
        engine.stats().quantized_tensor_count,
        engine.stats().mmap_bytes,
        threads,
        engine.supports_intended_mode(),
        engine.supports_speaker_conditioning(),
        mem_before_load.rss_kib,
        mem_after_load.rss_kib,
        mem_after_load.peak_rss_hwm_kib,
        mem_after_load.rss_anon_kib,
    );

    let mut golden_failed = false;

    for wav_arg in &cli.wav_paths {
        let wav_path = Path::new(wav_arg);
        let (pcm, sr) = read_wav_pcm16_mono_f32(wav_path).expect("failed to read wav");
        assert_eq!(sr, 16_000, "expected 16kHz wav");

        // Stage breakdown on warmup run
        let t_fe = Instant::now();
        let mut scratch = engine.frontend().new_scratchpad(pcm.len().max(480));
        let mel = engine.frontend().extract(&pcm, &mut scratch);
        let fe_ms = t_fe.elapsed().as_secs_f64() * 1000.0;

        let t_enc = Instant::now();
        let (enc_proj, out_len) = engine
            .encoder()
            .encode_mel_features(&mel)
            .expect("encode failed");
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

        let t_dec = Instant::now();
        let tokens = engine.decoder().decode_greedy(&enc_proj, out_len);
        let _ = engine.tokenizer().decode(&tokens);
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        // End-to-end warmup before timed iterations
        let mut last_res = engine.transcribe(&pcm).expect("warmup transcribe failed");
        let mem_before_iters = read_proc_mem();

        let mut times = Vec::with_capacity(cli.iters);
        for _ in 0..cli.iters {
            let r = engine.transcribe(&pcm).expect("transcribe failed");
            times.push(r.elapsed_ms);
            last_res = r;
        }
        let mem_after_iters = read_proc_mem();

        times.sort_by(f64::total_cmp);
        let min_ms = times[0];
        let med_ms = median_ms(&times);
        let p95_ms = percentile_ms(&times, 0.95);
        let audio_sec = last_res.audio_duration_secs;
        let rtf = if audio_sec > 0.0 {
            (med_ms / 1000.0) / audio_sec
        } else {
            0.0
        };
        let x_realtime = if rtf > 0.0 { 1.0 / rtf } else { 0.0 };
        let rss_delta_iters_kib =
            mem_after_iters.rss_kib as i64 - mem_before_iters.rss_kib as i64;

        let golden_match = cli.golden_text.as_deref().map(|expected| {
            let matched = last_res.text == expected;
            if !matched {
                golden_failed = true;
                eprintln!(
                    "GOLDEN_MISMATCH wav={wav_arg} expected={expected:?} actual={:?}",
                    last_res.text
                );
            }
            matched
        });

        println!(
            "WAV={} DUR={:.2}s ITERS={} FE_MS={:.1} ENC_MS={:.1} DEC_MS={:.1} MEDIAN_MS={:.2} MIN_MS={:.2} P95_MS={:.2} RTF={:.4} X_REALTIME={:.2}x THREADS={} PEAK_RSS_HWM_KIB={} RSS_ANON_KIB={} RSS_DELTA_ITERS_KIB={} TOKENS={} TEXT={}",
            wav_arg,
            audio_sec,
            cli.iters,
            fe_ms,
            enc_ms,
            dec_ms,
            med_ms,
            min_ms,
            p95_ms,
            rtf,
            x_realtime,
            threads,
            mem_after_iters.peak_rss_hwm_kib,
            mem_after_iters.rss_anon_kib,
            rss_delta_iters_kib,
            last_res.token_ids.len(),
            last_res.text,
        );

        if cli.streaming {
            const CHUNK_SAMPLES: usize = 5_600; // 350 ms simulated real-time partial cadence
            let mut stream_sess = HaasStreamingSession::new();
            let mut partial_times = Vec::new();
            let mut end = CHUNK_SAMPLES.min(pcm.len());
            while end < pcm.len() {
                if end >= 8_000 {
                    let p = stream_sess
                        .update_partial(&engine, &pcm[..end])
                        .expect("streaming partial failed");
                    partial_times.push(p.elapsed_ms);
                }
                end = (end + CHUNK_SAMPLES).min(pcm.len());
            }
            let committed_ratio = if !pcm.is_empty() {
                stream_sess.committed_samples() as f64 / pcm.len() as f64
            } else {
                0.0
            };
            let final_res = stream_sess
                .finalize(&engine, &pcm)
                .expect("streaming finalize failed");
            partial_times.sort_by(f64::total_cmp);
            let p_med = median_ms(&partial_times);
            let p_p95 = percentile_ms(&partial_times, 0.95);
            let exact_vs_offline = final_res.text == last_res.text;
            println!(
                "STREAMING WAV={} PARTIALS={} PARTIAL_MEDIAN_MS={:.2} PARTIAL_P95_MS={:.2} STOP_TO_TEXT_MS={:.2} COMMITTED_PREFIX_RATIO={:.3} EXACT_VS_OFFLINE={} TEXT={}",
                wav_arg,
                partial_times.len(),
                p_med,
                p_p95,
                final_res.elapsed_ms,
                committed_ratio,
                exact_vs_offline,
                final_res.text,
            );
        }

        if cli.v15_smoke {
            assert!(
                engine.supports_intended_mode(),
                "expected v1.5 model to support intended mode"
            );
            assert!(
                engine.supports_speaker_conditioning(),
                "expected v1.5 model to support speaker conditioning"
            );
            assert!(
                !last_res.text.trim().is_empty(),
                "verbatim transcript must be non-empty"
            );

            let intended = engine
                .transcribe_with_mode(&pcm, TranscriptMode::Intended)
                .expect("intended transcription failed");
            assert!(
                !intended.text.trim().is_empty(),
                "intended transcript must be non-empty"
            );
            println!(
                "V15_INTENDED WAV={} MS={:.2} RTF={:.4} TOKENS={} TEXT={}",
                wav_arg,
                intended.elapsed_ms,
                intended.rtf,
                intended.token_ids.len(),
                intended.text,
            );

            let streamed = engine
                .transcribe_buffered_streaming(
                    &pcm,
                    StreamConfig::default(),
                    TranscriptMode::Verbatim,
                )
                .expect("buffered streaming transcription failed");
            assert!(
                !streamed.text.trim().is_empty(),
                "buffered streaming transcript must be non-empty"
            );
            println!(
                "V15_BUFFERED_STREAM WAV={} MS={:.2} RTF={:.4} TOKENS={} TEXT={}",
                wav_arg,
                streamed.elapsed_ms,
                streamed.rtf,
                streamed.token_ids.len(),
                streamed.text,
            );

            let vp = SpeakerVoiceprint::from_slice(&[1.0f32; SPEAKER_EMBED_DIM])
                .expect("valid synthetic voiceprint");
            engine
                .set_speaker_voiceprint(Some(vp))
                .expect("set_speaker_voiceprint failed");
            let film_res = engine
                .transcribe_with_mode(&pcm, TranscriptMode::Verbatim)
                .expect("FiLM-conditioned transcription failed");
            engine
                .set_speaker_voiceprint(None)
                .expect("clear speaker_voiceprint failed");
            println!(
                "V15_FILM_SMOKE WAV={} MS={:.2} RTF={:.4} TOKENS={} TEXT={}",
                wav_arg,
                film_res.elapsed_ms,
                film_res.rtf,
                film_res.token_ids.len(),
                film_res.text,
            );
        }

        if cli.emit_json {
            let report = BenchClipReport {
                wav: wav_arg.clone(),
                iters: cli.iters,
                model_load_ms,
                rss_before_load_kib: mem_before_load.rss_kib,
                rss_after_load_kib: mem_after_load.rss_kib,
                peak_rss_hwm_kib: mem_after_iters.peak_rss_hwm_kib,
                rss_anon_kib: mem_after_iters.rss_anon_kib,
                rss_delta_iters_kib,
                fe_ms,
                enc_ms,
                dec_ms,
                median_ms: med_ms,
                min_ms,
                p95_ms,
                audio_sec,
                rtf,
                x_realtime,
                threads,
                token_count: last_res.token_ids.len(),
                text: last_res.text,
                golden_match,
            };
            let json = serde_json::to_string(&report).expect("failed to serialize bench report");
            println!("BENCH_JSON:{json}");
        }
    }

    if golden_failed {
        std::process::exit(1);
    }
}
