//! Real-time microphone capture via `cpal` into lock-free 16 kHz mono `PcmRingBuffer`.

use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use ohv_win_io::{PcmRingBuffer, StreamingDownsampler16k};

use crate::storage::DEFAULT_MIC_LABEL;

/// Lists clean, human-readable input microphones.
/// On Linux (PipeWire/PulseAudio), prefers `pactl list sources` (excluding `.monitor` loopbacks)
/// so users see real microphones instead of raw ALSA plugins (`lavrate`, `speexrate`, `null`, etc.).
pub fn list_input_devices() -> Vec<String> {
    let mut names = vec![DEFAULT_MIC_LABEL.to_string()];

    #[cfg(target_os = "linux")]
    {
        if let Some(pa_mics) = list_pipewire_microphones() {
            for mic in pa_mics {
                if !names.contains(&mic) {
                    names.push(mic);
                }
            }
            return names;
        }
    }

    let host = cpal::default_host();
    if let Ok(devices) = host.input_devices() {
        for dev in devices {
            if let Ok(name) = dev.name() {
                if !name.is_empty() && !is_alsa_virtual_noise(&name) && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
    }
    names
}

#[cfg(target_os = "linux")]
fn list_pipewire_microphones() -> Option<Vec<String>> {
    let out = std::process::Command::new("pactl")
        .args(["list", "sources"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut result = Vec::new();
    let mut current_is_monitor = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed.strip_prefix("Name:") {
            current_is_monitor = name.trim().ends_with(".monitor");
        } else if let Some(desc) = trimmed.strip_prefix("Description:") {
            if !current_is_monitor {
                let d = desc.trim();
                if !d.is_empty() && !result.iter().any(|x| x == d) {
                    result.push(d.to_string());
                }
            }
        }
    }
    Some(result)
}

fn is_alsa_virtual_noise(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "null"
            | "default"
            | "lavrate"
            | "samplerate"
            | "speexrate"
            | "speex"
            | "upmix"
            | "vdownmix"
            | "oss"
            | "jack"
            | "pipewire"
            | "pulse"
    ) || lower.starts_with("sysdefault:")
        || lower.starts_with("front:")
        || lower.starts_with("surround")
        || lower.starts_with("iec958")
        || lower.starts_with("dmix")
        || lower.starts_with("dsnoop")
        || lower.starts_with("hdmi")
        || lower.starts_with("usbstream")
}

#[cfg(target_os = "linux")]
fn resolve_pipewire_source_name(description: &str) -> Option<String> {
    let out = std::process::Command::new("pactl")
        .args(["list", "sources"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut current_name: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(name) = trimmed.strip_prefix("Name:") {
            current_name = Some(name.trim().to_string());
        } else if let Some(desc) = trimmed.strip_prefix("Description:") {
            if desc.trim() == description {
                if let Some(ref name) = current_name {
                    if !name.ends_with(".monitor") {
                        return Some(name.clone());
                    }
                }
            }
        }
    }
    None
}

/// Downmixes interleaved multi-channel f32 samples into mono without phase cancellation
/// or single-channel attenuation (common on laptop digital microphone arrays).
fn downmix_to_mono(interleaved: &[f32], channels: usize, mono: &mut Vec<f32>) {
    mono.clear();
    if channels <= 1 {
        mono.extend_from_slice(interleaved);
        return;
    }
    if channels == 2 {
        let mut e_l = 0.0_f64;
        let mut e_r = 0.0_f64;
        let mut dot = 0.0_f64;
        for frame in interleaved.chunks_exact(2) {
            let l = frame[0] as f64;
            let r = frame[1] as f64;
            e_l += l * l;
            e_r += r * r;
            dot += l * r;
        }
        if e_r < e_l * 0.05 {
            for frame in interleaved.chunks_exact(2) {
                mono.push(frame[0]);
            }
        } else if e_l < e_r * 0.05 {
            for frame in interleaved.chunks_exact(2) {
                mono.push(frame[1]);
            }
        } else if dot < 0.0 {
            // Anti-phase stereo DMIC array: subtract to combine constructively
            for frame in interleaved.chunks_exact(2) {
                mono.push((frame[0] - frame[1]) * 0.5);
            }
        } else {
            for frame in interleaved.chunks_exact(2) {
                mono.push((frame[0] + frame[1]) * 0.5);
            }
        }
        return;
    }
    for frame in interleaved.chunks(channels) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / frame.len() as f32);
    }
}

fn build_stream_for_config(
    device: &cpal::Device,
    supported: cpal::SupportedStreamConfig,
    ring: Arc<PcmRingBuffer>,
) -> Result<(Stream, u32), String> {
    let sample_rate = supported.sample_rate().0;
    let channels = supported.channels().max(1) as usize;
    let sample_format = supported.sample_format();
    let config: StreamConfig = supported.into();

    let err_fn = |err| {
        eprintln!("[ohv-audio] input stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            device
                .build_input_stream(
                    &config,
                    move |data: &[f32], _| {
                        downmix_to_mono(data, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (F32): {e}"))?
        }
        SampleFormat::F64 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            device
                .build_input_stream(
                    &config,
                    move |data: &[f64], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| s as f32));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (F64): {e}"))?
        }
        SampleFormat::I32 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 1.0_f32 / (i32::MAX as f32);
            device
                .build_input_stream(
                    &config,
                    move |data: &[i32], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| (s as f32) * inv));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (I32): {e}"))?
        }
        SampleFormat::U32 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 2.0_f64 / (u32::MAX as f64);
            device
                .build_input_stream(
                    &config,
                    move |data: &[u32], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| ((s as f64) * inv - 1.0) as f32));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (U32): {e}"))?
        }
        SampleFormat::I16 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 1.0_f32 / (i16::MAX as f32);
            device
                .build_input_stream(
                    &config,
                    move |data: &[i16], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| (s as f32) * inv));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (I16): {e}"))?
        }
        SampleFormat::U16 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 2.0_f32 / (u16::MAX as f32);
            device
                .build_input_stream(
                    &config,
                    move |data: &[u16], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| (s as f32) * inv - 1.0));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (U16): {e}"))?
        }
        SampleFormat::I8 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 1.0_f32 / (i8::MAX as f32);
            device
                .build_input_stream(
                    &config,
                    move |data: &[i8], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| (s as f32) * inv));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (I8): {e}"))?
        }
        SampleFormat::U8 => {
            let mut ds = StreamingDownsampler16k::new(sample_rate);
            let mut f32_buf = Vec::with_capacity(4096);
            let mut mono = Vec::with_capacity(2048);
            let mut out_16k = Vec::with_capacity(1024);
            let inv = 2.0_f32 / (u8::MAX as f32);
            device
                .build_input_stream(
                    &config,
                    move |data: &[u8], _| {
                        f32_buf.clear();
                        f32_buf.extend(data.iter().map(|&s| (s as f32) * inv - 1.0));
                        downmix_to_mono(&f32_buf, channels, &mut mono);
                        out_16k.clear();
                        ds.process(&mono, &mut out_16k);
                        ring.push_slice(&out_16k);
                    },
                    err_fn,
                    None,
                )
                .map_err(|e| format!("マイクストリーム作成に失敗 (U8): {e}"))?
        }
        other => {
            return Err(format!("未対応のマイクサンプル形式: {other:?}"));
        }
    };

    stream
        .play()
        .map_err(|e| format!("マイク録音の開始に失敗: {e}"))?;
    Ok((stream, sample_rate))
}

pub struct LiveMicCapture {
    _stream: Stream,
    device_name: String,
    sample_rate: u32,
}

impl LiveMicCapture {
    pub fn start(
        requested_device: Option<&str>,
        ring: Arc<PcmRingBuffer>,
    ) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        if let Some(desc) = requested_device {
            if !desc.is_empty() && desc != DEFAULT_MIC_LABEL {
                if let Some(pw_name) = resolve_pipewire_source_name(desc) {
                    let _ = std::process::Command::new("pactl")
                        .args(["set-default-source", &pw_name])
                        .status();
                }
            }
        }

        let host = cpal::default_host();
        let mut candidates: Vec<cpal::Device> = Vec::new();

        if let Some(name) = requested_device {
            if !name.is_empty() && name != DEFAULT_MIC_LABEL {
                if let Ok(devs) = host.input_devices() {
                    if let Some(found) = devs.into_iter().find(|d| d.name().ok().as_deref() == Some(name)) {
                        candidates.push(found);
                    }
                }
            }
        }
        if let Some(def) = host.default_input_device() {
            candidates.push(def);
        }
        if let Ok(devs) = host.input_devices() {
            let all: Vec<cpal::Device> = devs.collect();
            for preferred in ["pipewire", "pulse", "default"] {
                if let Some(d) = all.iter().find(|d| d.name().ok().as_deref() == Some(preferred)) {
                    let cname = d.name().unwrap_or_default();
                    if !candidates.iter().any(|c| c.name().ok().as_deref() == Some(cname.as_str())) {
                        candidates.push(d.clone());
                    }
                }
            }
        }

        if candidates.is_empty() {
            return Err("利用可能なマイクデバイスが見つかりません".to_string());
        }

        let mut last_err = String::from("マイクの初期化に失敗しました");
        for device in candidates {
            let device_name = device
                .name()
                .unwrap_or_else(|_| DEFAULT_MIC_LABEL.to_string());

            if let Ok(supported) = device.default_input_config() {
                match build_stream_for_config(&device, supported, Arc::clone(&ring)) {
                    Ok((stream, sample_rate)) => {
                        return Ok(Self {
                            _stream: stream,
                            device_name,
                            sample_rate,
                        });
                    }
                    Err(e) => {
                        last_err = e;
                    }
                }
            }

            // Fallback: try supported input configs (prefer F32/I16/I32 at 16kHz or 48kHz)
            if let Ok(configs) = device.supported_input_configs() {
                let mut list: Vec<cpal::SupportedStreamConfigRange> = configs.collect();
                list.sort_by_key(|cfg| match cfg.sample_format() {
                    SampleFormat::F32 => 0,
                    SampleFormat::I16 => 1,
                    SampleFormat::I32 => 2,
                    _ => 3,
                });
                for range in list {
                    let sr = if range.min_sample_rate().0 <= 16_000
                        && range.max_sample_rate().0 >= 16_000
                    {
                        cpal::SampleRate(16_000)
                    } else if range.min_sample_rate().0 <= 48_000
                        && range.max_sample_rate().0 >= 48_000
                    {
                        cpal::SampleRate(48_000)
                    } else {
                        range.max_sample_rate()
                    };
                    let cfg = range.with_sample_rate(sr);
                    match build_stream_for_config(&device, cfg, Arc::clone(&ring)) {
                        Ok((stream, sample_rate)) => {
                            return Ok(Self {
                                _stream: stream,
                                device_name,
                                sample_rate,
                            });
                        }
                        Err(e) => {
                            last_err = e;
                        }
                    }
                }
            }
        }

        Err(last_err)
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}
