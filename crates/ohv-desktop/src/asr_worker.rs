//! Real ASR model catalog, Hugging Face streaming downloader, and local inference backend.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ohv_haas_ternary::{HaasConfig, HaasTernaryEngine};
use ohv_speech_ffi::{LoadParams, SpeechLibrary, SpeechModel, TranscribeOptions};
use ohv_ui_app::ModelCardState;

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub engine_kind: &'static str,
    pub size_label: &'static str,
    pub description: &'static str,
    pub filename: &'static str,
    pub download_url: &'static str,
    pub recommended: bool,
}

pub const DESKTOP_MODEL_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: "speech-kotoba-whisper-v2.0-q5",
        name: "Kotoba-Whisper v2.0 (GGML Q5_0)",
        engine_kind: "speech.cpp / whisper",
        size_label: "538 MB",
        description: "日本語特化・高精度。speech.cpp C-API 4.x または whisper-cli で即座にローカル認識。",
        filename: "ggml-kotoba-whisper-v2.0-q5_0.bin",
        download_url: "https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-ggml/resolve/main/ggml-kotoba-whisper-v2.0-q5_0.bin",
        recommended: true,
    },
    CatalogEntry {
        id: "haas-ja-v1.0-ternary",
        name: "Haas-ja-v1.0-Ternary (3値量子化)",
        engine_kind: "Haas Native Rust",
        size_label: "166 MB",
        description: "FastConformer 24層 + KDA 3値量子化ネイティブモデル（ゼロコピー mmap 読込対応）。",
        filename: "haas-ja-v1.0-ternary.safetensors",
        download_url: "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/model.safetensors",
        recommended: true,
    },
    CatalogEntry {
        id: "speech-whisper-large-v3-turbo-q5",
        name: "Whisper Large v3 Turbo (GGML Q5_0)",
        engine_kind: "speech.cpp / whisper",
        size_label: "574 MB",
        description: "多言語・英日混在に強い高速 Whisper モデル。",
        filename: "ggml-large-v3-turbo-q5_0.bin",
        download_url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        recommended: false,
    },
    CatalogEntry {
        id: "silero-vad-v5",
        name: "Silero VAD v5 (GGML)",
        engine_kind: "speech.cpp VAD",
        size_label: "1.2 MB",
        description: "クリック音や環境ノイズを除外する超軽量ハイブリッド VAD モデル。",
        filename: "ggml-silero-v5.1.2.bin",
        download_url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin",
        recommended: false,
    },
];

pub fn find_catalog_entry(model_id: &str) -> Option<&'static CatalogEntry> {
    DESKTOP_MODEL_CATALOG.iter().find(|e| e.id == model_id)
}

pub fn model_file_path(models_dir: &Path, entry: &CatalogEntry) -> PathBuf {
    models_dir.join(entry.filename)
}

pub fn scan_model_cards(models_dir: &Path) -> Vec<ModelCardState> {
    DESKTOP_MODEL_CATALOG
        .iter()
        .map(|entry| {
            let path = model_file_path(models_dir, entry);
            let installed = path
                .metadata()
                .map(|m| m.is_file() && m.len() > 1024)
                .unwrap_or(false);
            ModelCardState {
                id: entry.id.to_string(),
                name: entry.name.to_string(),
                engine_kind: entry.engine_kind.to_string(),
                size_label: entry.size_label.to_string(),
                description: entry.description.to_string(),
                installed,
                downloading_pct: None,
                recommended: entry.recommended,
            }
        })
        .collect()
}

pub fn download_model(
    entry: &CatalogEntry,
    models_dir: &Path,
    mut on_progress: impl FnMut(u8),
) -> Result<PathBuf, String> {
    fs::create_dir_all(models_dir).map_err(|e| format!("models フォルダ作成に失敗: {e}"))?;
    let final_path = model_file_path(models_dir, entry);
    let part_path = final_path.with_extension("part");

    let resp = ureq::get(entry.download_url)
        .set("User-Agent", "OpenHinoVoice/1.0")
        .call()
        .map_err(|e| format!("ダウンロード接続に失敗 ({}): {e}", entry.name))?;

    let total_bytes: u64 = resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let mut reader = resp.into_reader();
    let mut file = File::create(&part_path).map_err(|e| format!("一時ファイル作成に失敗: {e}"))?;
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_pct: u8 = 0;
    on_progress(0);

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("ダウンロード受信エラー: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("書き込みエラー: {e}"))?;
        downloaded += n as u64;
        if total_bytes > 0 {
            let pct = ((downloaded.saturating_mul(100)) / total_bytes).min(100) as u8;
            if pct != last_pct {
                last_pct = pct;
                on_progress(pct);
            }
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    drop(file);

    fs::rename(&part_path, &final_path)
        .map_err(|e| format!("モデルファイル配置に失敗: {e}"))?;
    on_progress(100);
    Ok(final_path)
}

pub struct AsrTranscription {
    pub raw_text: String,
    pub asr_ms: f32,
}

pub struct AsrEngineManager {
    speech_lib: Option<SpeechLibrary>,
    loaded_speech_id: Option<String>,
    loaded_speech_model: Option<SpeechModel>,
    loaded_haas: Option<HaasTernaryEngine>,
}

impl AsrEngineManager {
    pub fn new() -> Self {
        let speech_lib = SpeechLibrary::try_load(None).ok();
        Self {
            speech_lib,
            loaded_speech_id: None,
            loaded_speech_model: None,
            loaded_haas: None,
        }
    }

    pub fn transcribe(
        &mut self,
        model_id: &str,
        models_dir: &Path,
        pcm_16k: &[f32],
    ) -> Result<AsrTranscription, String> {
        if pcm_16k.len() < 1600 {
            return Err("音声が短すぎます（0.1秒以上話してください）。".to_string());
        }

        let entry = find_catalog_entry(model_id)
            .ok_or_else(|| format!("不明なモデル ID: {model_id}"))?;
        let path = model_file_path(models_dir, entry);
        if !path.exists() {
            return Err(format!(
                "モデル「{}」が未ダウンロードです。「モデル」タブからダウンロードしてください。",
                entry.name
            ));
        }

        if model_id == "haas-ja-v1.0-ternary" {
            if self.loaded_haas.is_none() {
                let engine = HaasTernaryEngine::load(&path, HaasConfig::default())
                    .map_err(|e| format!("Haas モデル読込失敗: {e}"))?;
                self.loaded_haas = Some(engine);
            }
            let engine = self.loaded_haas.as_mut().unwrap();
            let res = engine
                .transcribe(pcm_16k)
                .map_err(|e| format!("Haas 推論失敗: {e}"))?;
            if res.text.trim().is_empty() {
                return Err(format!(
                    "Haas-ja-v1.0-Ternary の mmap 読込とメル特徴量抽出 ({:.1}ms) まで完了しました。3値 GEMV 推論カーネルは次フェーズ実装中のため、今すぐ日本語認識する場合は Kotoba-Whisper v2.0 を選択してください。",
                    res.frontend_ms
                ));
            }
            return Ok(AsrTranscription {
                raw_text: res.text,
                asr_ms: res.total_ms,
            });
        }

        // 1. Try direct in-process speech.cpp C-API 4.x (`libspeech.so.4` / `speech.dll`)
        if let Some(ref lib) = self.speech_lib {
            if self.loaded_speech_id.as_deref() != Some(model_id) {
                let model = lib
                    .load_model(&path, &LoadParams::default())
                    .map_err(|e| format!("speech.cpp モデル読込失敗: {e}"))?;
                self.loaded_speech_model = Some(model);
                self.loaded_speech_id = Some(model_id.to_string());
            }
            if let Some(ref model) = self.loaded_speech_model {
                let t0 = Instant::now();
                let mut opts = TranscribeOptions::default();
                opts.language = Some("ja".to_string());
                let res = model
                    .transcribe(pcm_16k, 16_000, &opts)
                    .map_err(|e| format!("speech.cpp 推論失敗: {e}"))?;
                return Ok(AsrTranscription {
                    raw_text: res.text.trim().to_string(),
                    asr_ms: t0.elapsed().as_secs_f32() * 1000.0,
                });
            }
        }

        // 2. Fallback: local `whisper-cli` / `speech-cli` binary if installed on PATH
        transcribe_via_cli(&path, pcm_16k)
    }
}

fn transcribe_via_cli(model_path: &Path, pcm_16k: &[f32]) -> Result<AsrTranscription, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let wav_path = std::env::temp_dir().join(format!("ohv_utt_{stamp}.wav"));
    write_wav_16k_mono(&wav_path, pcm_16k)?;

    let t0 = Instant::now();
    let cli_candidates: &[(&str, Vec<String>)] = &[
        (
            "whisper-cli",
            vec![
                "-m".into(),
                model_path.to_string_lossy().into_owned(),
                "-f".into(),
                wav_path.to_string_lossy().into_owned(),
                "-l".into(),
                "ja".into(),
                "-nt".into(),
            ],
        ),
        (
            "speech-cli",
            vec![
                "--model".into(),
                model_path.to_string_lossy().into_owned(),
                "--file".into(),
                wav_path.to_string_lossy().into_owned(),
                "--language".into(),
                "ja".into(),
            ],
        ),
    ];

    for (bin, args) in cli_candidates {
        if let Ok(output) = Command::new(bin).args(args).output() {
            let _ = fs::remove_file(&wav_path);
            if output.status.success() {
                let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
                return Ok(AsrTranscription {
                    raw_text: text,
                    asr_ms: t0.elapsed().as_secs_f32() * 1000.0,
                });
            } else {
                let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(format!("{bin} 実行エラー: {err}"));
            }
        }
    }

    let _ = fs::remove_file(&wav_path);
    Err("speech.cpp 共有ライブラリ（libspeech.so.4 / speech.dll）または whisper-cli が見つかりません。モデルファイルは配置済みです。".to_string())
}

fn write_wav_16k_mono(path: &Path, pcm: &[f32]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("一時WAV作成に失敗: {e}"))?;
    let data_bytes = (pcm.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let sample_rate: u32 = 16_000;
    let byte_rate: u32 = sample_rate * 2;

    f.write_all(b"RIFF").map_err(|e| e.to_string())?;
    f.write_all(&riff_size.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    f.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // PCM
    f.write_all(&1u16.to_le_bytes()).map_err(|e| e.to_string())?; // Mono
    f.write_all(&sample_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&byte_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&2u16.to_le_bytes()).map_err(|e| e.to_string())?; // BlockAlign
    f.write_all(&16u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // BitsPerSample
    f.write_all(b"data").map_err(|e| e.to_string())?;
    f.write_all(&data_bytes.to_le_bytes())
        .map_err(|e| e.to_string())?;

    for &s in pcm {
        let clamped = s.clamp(-1.0, 1.0);
        let i = (clamped * i16::MAX as f32) as i16;
        f.write_all(&i.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}
