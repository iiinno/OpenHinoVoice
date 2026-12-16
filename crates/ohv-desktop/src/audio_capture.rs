//! Real-time microphone capture via `cpal` into lock-free 16 kHz mono `PcmRingBuffer`.

use std::sync::Arc;

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream, StreamConfig};
use ohv_win_io::{PcmRingBuffer, StreamingDownsampler16k};

use crate::storage::DEFAULT_MIC_LABEL;

pub fn list_input_devices() -> Vec<String> {
    let mut names = vec![DEFAULT_MIC_LABEL.to_string()];
    let host = cpal::default_host();
    if let Ok(devices) = host.input_devices() {
        for dev in devices {
            if let Ok(name) = dev.name() {
                if !name.is_empty() && !names.contains(&name) {
                    names.push(name);
                }
            }
        }
    }
    names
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
        let host = cpal::default_host();
        let device = match requested_device {
            Some(name) if !name.is_empty() && name != DEFAULT_MIC_LABEL => host
                .input_devices()
                .map_err(|e| format!("マイク一覧の取得に失敗: {e}"))?
                .find(|d| d.name().ok().as_deref() == Some(name))
                .or_else(|| host.default_input_device())
                .ok_or_else(|| "利用可能なマイクが見つかりません".to_string())?,
            _ => host
                .default_input_device()
                .ok_or_else(|| "既定のマイクデバイスが見つかりません".to_string())?,
        };

        let device_name = device
            .name()
            .unwrap_or_else(|_| DEFAULT_MIC_LABEL.to_string());
        let supported = device
            .default_input_config()
            .map_err(|e| format!("マイク設定の取得に失敗 ({device_name}): {e}"))?;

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
                            mono.clear();
                            if channels == 1 {
                                mono.extend_from_slice(data);
                            } else {
                                for frame in data.chunks(channels) {
                                    let sum: f32 = frame.iter().copied().sum();
                                    mono.push(sum / frame.len() as f32);
                                }
                            }
                            out_16k.clear();
                            ds.process(&mono, &mut out_16k);
                            ring.push_slice(&out_16k);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("マイクストリーム作成に失敗: {e}"))?
            }
            SampleFormat::I16 => {
                let mut ds = StreamingDownsampler16k::new(sample_rate);
                let mut mono = Vec::with_capacity(2048);
                let mut out_16k = Vec::with_capacity(1024);
                device
                    .build_input_stream(
                        &config,
                        move |data: &[i16], _| {
                            mono.clear();
                            for frame in data.chunks(channels) {
                                let sum: f32 =
                                    frame.iter().map(|&s| s as f32 / i16::MAX as f32).sum();
                                mono.push(sum / frame.len() as f32);
                            }
                            out_16k.clear();
                            ds.process(&mono, &mut out_16k);
                            ring.push_slice(&out_16k);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("マイクストリーム作成に失敗: {e}"))?
            }
            SampleFormat::U16 => {
                let mut ds = StreamingDownsampler16k::new(sample_rate);
                let mut mono = Vec::with_capacity(2048);
                let mut out_16k = Vec::with_capacity(1024);
                device
                    .build_input_stream(
                        &config,
                        move |data: &[u16], _| {
                            mono.clear();
                            for frame in data.chunks(channels) {
                                let sum: f32 = frame
                                    .iter()
                                    .map(|&s| (s as f32 / u16::MAX as f32) * 2.0 - 1.0)
                                    .sum();
                                mono.push(sum / frame.len() as f32);
                            }
                            out_16k.clear();
                            ds.process(&mono, &mut out_16k);
                            ring.push_slice(&out_16k);
                        },
                        err_fn,
                        None,
                    )
                    .map_err(|e| format!("マイクストリーム作成に失敗: {e}"))?
            }
            other => {
                return Err(format!("未対応のマイクサンプル形式: {other:?}"));
            }
        };

        stream
            .play()
            .map_err(|e| format!("マイク録音の開始に失敗: {e}"))?;

        Ok(Self {
            _stream: stream,
            device_name,
            sample_rate,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}
