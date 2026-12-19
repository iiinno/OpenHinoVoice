//! Real OpenHinoVoice ASR model catalog (native Haas-ja-v1.0/v1.5 Ternary & Q4 + official speech.cpp models),
//! Hugging Face streaming downloader with SHA-256 verification, speech.cpp cache detection,
//! and local inference backends.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ohv_haas_ternary::{
    HaasTernaryEngine, StreamConfig, TranscriptMode, HAAS_V15_Q4_SHA256, HAAS_V15_Q4_URL,
    HAAS_V15_TERNARY_SHA256, HAAS_V15_TERNARY_URL,
};
use ohv_speech_ffi::{LoadParams, SpeechLibrary, SpeechModel, TranscribeOptions};
use ohv_ui_app::ModelCardState;
use sha2::{Digest, Sha256};

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub const HAAS_TERNARY_MODEL_ID: &str = "haas-ja-v1.0-ternary";
pub const HAAS_V15_TERNARY_MODEL_ID: &str = "haas-ja-v1.5-ternary";
pub const HAAS_V15_Q4_MODEL_ID: &str = "haas-ja-v1.5-q4";

#[derive(Debug, Clone, Copy)]
pub struct CatalogEntry {
    pub id: &'static str,
    pub name: &'static str,
    pub engine_kind: &'static str,
    pub size_label: &'static str,
    pub size_mb: u32,
    pub description: &'static str,
    pub filename: &'static str,
    pub download_url: &'static str,
    pub sha256: &'static str,
    pub recommended: bool,
}

/// Official OpenHinoVoice Japanese ASR model catalog (native Haas v1.0/v1.5 Ternary & Q4 + speech.cpp models).
pub const DESKTOP_MODEL_CATALOG: &[CatalogEntry] = &[
    CatalogEntry {
        id: HAAS_V15_TERNARY_MODEL_ID,
        name: "Haas-ja-v1.5 Ternary（日本語特化・超高速）",
        engine_kind: "haas-ternary",
        size_label: "168 MB",
        size_mb: 168,
        description: "v1.5 ネイティブ超高速・日本語特化モデル（約168MB）。追加ランタイム不要で、Verbatim / Intended モードとバッファ付きストリーミングに対応します。",
        filename: "haas-ja-v1.5-ternary.safetensors",
        download_url: HAAS_V15_TERNARY_URL,
        sha256: HAAS_V15_TERNARY_SHA256,
        recommended: true,
    },
    CatalogEntry {
        id: HAAS_V15_Q4_MODEL_ID,
        name: "Haas-ja-v1.5 Q4（日本語特化・高精度）",
        engine_kind: "haas-ternary",
        size_label: "323 MB",
        size_mb: 323,
        description: "v1.5 ネイティブ 4-bit 量子化モデル（約323MB）。Ternary より高精度で、Verbatim / Intended モードとバッファ付きストリーミングに対応します。",
        filename: "haas-ja-v1.5-q4.safetensors",
        download_url: HAAS_V15_Q4_URL,
        sha256: HAAS_V15_Q4_SHA256,
        recommended: true,
    },
    CatalogEntry {
        id: HAAS_TERNARY_MODEL_ID,
        name: "Haas-ja-v1.0 Ternary（日本語特化・超高速）",
        engine_kind: "haas-ternary",
        size_label: "167 MB",
        size_mb: 167,
        description: "ネイティブ超高速・日本語特化モデル。約167MBの軽量サイズで、追加ランタイム不要のまま軽快に動作します。",
        filename: "haas-ja-ternary.safetensors",
        download_url: "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/haas-ja-ternary.safetensors",
        sha256: "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f",
        recommended: true,
    },
    CatalogEntry {
        id: "haas-ja-v1.5:q4_k",
        name: "Haas v1.5 Q4_K (speech.cpp 0.20.0+)",
        engine_kind: "speech.cpp",
        size_label: "362 MB",
        size_mb: 362,
        description: "v1.5 標準量子化 GGUF。Verbatim / Intended モード・ストリーミング対応（speech.cpp 0.20.0+ が必要）。",
        filename: "Haas-629M-ja-v1.5-Q4_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF/resolve/main/Haas-629M-ja-v1.5-Q4_K.gguf",
        sha256: "7b3070e07c37450d1d66a9bf90d7edb7d753e653aa2f40038f57bb9fed594daf",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.5:q5_k",
        name: "Haas v1.5 Q5_K (speech.cpp 0.20.0+)",
        engine_kind: "speech.cpp",
        size_label: "434 MB",
        size_mb: 434,
        description: "v1.5 Q4_K より少し高精度なバランス版 GGUF（speech.cpp 0.20.0+ が必要）。",
        filename: "Haas-629M-ja-v1.5-Q5_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF/resolve/main/Haas-629M-ja-v1.5-Q5_K.gguf",
        sha256: "dcf8e22a351ea156bb48109c22c36e8f1b8c35c5669c5a3841679286b47e457d",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.5:q6_k",
        name: "Haas v1.5 Q6_K (speech.cpp 0.20.0+)",
        engine_kind: "speech.cpp",
        size_label: "512 MB",
        size_mb: 512,
        description: "v1.5 Q8_0 に近い認識精度を保ちつつ容量を抑えた GGUF（speech.cpp 0.20.0+ が必要）。",
        filename: "Haas-629M-ja-v1.5-Q6_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF/resolve/main/Haas-629M-ja-v1.5-Q6_K.gguf",
        sha256: "46d3563d5903d2fde20454fd3d61c630a9a45c5e682636fd55738da96c2dfca2",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.5",
        name: "Haas v1.5 Q8_0 (speech.cpp 0.20.0+)",
        engine_kind: "speech.cpp",
        size_label: "652 MB",
        size_mb: 652,
        description: "v1.5 高精度版 GGUF。メモリに余裕がある環境で正確さを重視したい場合向け（speech.cpp 0.20.0+ が必要）。",
        filename: "Haas-629M-ja-v1.5-Q8_0.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF/resolve/main/Haas-629M-ja-v1.5-Q8_0.gguf",
        sha256: "33e969d6609e7f511b2bdadbbe32630ce86ec68f179c9d8ee51639d07aea294b",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.5:f16",
        name: "Haas v1.5 F16 (speech.cpp 0.20.0+)",
        engine_kind: "speech.cpp",
        size_label: "1.20 GB",
        size_mb: 1202,
        description: "v1.5 非量子化 F16 リファレンス GGUF（speech.cpp 0.20.0+ が必要）。",
        filename: "Haas-629M-ja-v1.5-F16.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.5-GGUF/resolve/main/Haas-629M-ja-v1.5-F16.gguf",
        sha256: "e3adf01d1a4619926c7c6c05f0dcee2d8eed9019a18b732becb9033784c33661",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.0:q4_k",
        name: "Haas v1.0 Q4_K",
        engine_kind: "speech.cpp",
        size_label: "0.35 GB",
        size_mb: 358,
        description: "既定モデル。速度と日本語精度のバランスが最も良い標準量子化版。",
        filename: "Haas-616M-ja-v1.0-Q4_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF/resolve/main/Haas-616M-ja-v1.0-Q4_K.gguf",
        sha256: "",
        recommended: true,
    },
    CatalogEntry {
        id: "haas-ja-v1.0:q5_k",
        name: "Haas v1.0 Q5_K",
        engine_kind: "speech.cpp",
        size_label: "0.43 GB",
        size_mb: 440,
        description: "Q4_K より少し高精度なバランス版。",
        filename: "Haas-616M-ja-v1.0-Q5_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF/resolve/main/Haas-616M-ja-v1.0-Q5_K.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.0:q6_k",
        name: "Haas v1.0 Q6_K",
        engine_kind: "speech.cpp",
        size_label: "0.51 GB",
        size_mb: 522,
        description: "Q8_0 に近い認識精度を保ちつつ容量を抑えたモデル。",
        filename: "Haas-616M-ja-v1.0-Q6_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF/resolve/main/Haas-616M-ja-v1.0-Q6_K.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.0",
        name: "Haas v1.0 Q8_0",
        engine_kind: "speech.cpp",
        size_label: "0.66 GB",
        size_mb: 676,
        description: "高精度版。メモリに余裕がある環境で正確さを重視したい場合向け。",
        filename: "Haas-616M-ja-v1.0-Q8_0.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF/resolve/main/Haas-616M-ja-v1.0-Q8_0.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.0-dialogue:q4_k",
        name: "Haas 対話向け Q4_K",
        engine_kind: "speech.cpp",
        size_label: "0.35 GB",
        size_mb: 358,
        description: "自然な話し言葉・対話の聞き取りに強い軽量モデル。",
        filename: "Haas-616M-ja-dialogue-v1.0-Q4_K.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-dialogue-GGUF/resolve/main/Haas-616M-ja-dialogue-v1.0-Q4_K.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "haas-ja-v1.0-dialogue",
        name: "Haas 対話向け Q8_0",
        engine_kind: "speech.cpp",
        size_label: "0.66 GB",
        size_mb: 676,
        description: "自然な話し言葉・対話向けの高精度モデル。",
        filename: "Haas-616M-ja-dialogue-v1.0-Q8_0.gguf",
        download_url: "https://huggingface.co/sakasegawa/Haas-ja-v1.0-dialogue-GGUF/resolve/main/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "kanaria-v1.0",
        name: "Kanaria v1.0",
        engine_kind: "speech.cpp",
        size_label: "0.28 GB",
        size_mb: 287,
        description: "軽量・高速。スペックを抑えた PC でも軽快に動作します。",
        filename: "Kanaria-262M-v1.0-Q8_0.gguf",
        download_url: "https://huggingface.co/sakasegawa/kanaria-GGUF/resolve/main/Kanaria-262M-v1.0-Q8_0.gguf",
        sha256: "",
        recommended: false,
    },
    CatalogEntry {
        id: "reazonspeech-v2",
        name: "ReazonSpeech v2",
        engine_kind: "speech.cpp",
        size_label: "0.63 GB",
        size_mb: 645,
        description: "長めの発話や日本語放送音声に強い FastConformer モデル。",
        filename: "reazonspeech-nemo-619M-v2-Q8_0.gguf",
        download_url: "https://huggingface.co/sakasegawa/reazonspeech-nemo-v2-GGUF/resolve/main/reazonspeech-nemo-619M-v2-Q8_0.gguf",
        sha256: "",
        recommended: false,
    },
];

fn is_haas_ternary_entry(entry: &CatalogEntry) -> bool {
    entry.engine_kind == "haas-ternary" || entry.filename.ends_with(".safetensors")
}

fn is_haas_ternary_model(model_id: &str, path: &Path) -> bool {
    find_catalog_entry(model_id).is_some_and(|e| e.engine_kind == "haas-ternary")
        || path
            .extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
}

fn is_haas_v15_speech_cpp_model(model_id: &str) -> bool {
    model_id == "haas-ja-v1.5" || model_id.starts_with("haas-ja-v1.5:")
}

fn effective_mode_for_engine(
    engine: &HaasTernaryEngine,
    requested: TranscriptMode,
) -> TranscriptMode {
    if requested == TranscriptMode::Intended && !engine.supports_intended_mode() {
        eprintln!(
            "[ohv-asr] transcript_mode=intended requested, but loaded model does not support intended mode; falling back to verbatim"
        );
        TranscriptMode::Verbatim
    } else {
        requested
    }
}

fn format_sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

pub fn find_catalog_entry(model_id: &str) -> Option<&'static CatalogEntry> {
    DESKTOP_MODEL_CATALOG.iter().find(|e| e.id == model_id)
}

pub fn model_file_path(models_dir: &Path, entry: &CatalogEntry) -> PathBuf {
    models_dir.join(entry.filename)
}

fn find_speech_cli() -> Option<PathBuf> {
    if let Some(home) = dirs::home_dir() {
        let local_bin = home.join(".local/bin/speech");
        if local_bin.is_file() {
            return Some(local_bin);
        }
    }
    for candidate in ["speech", "speech.exe", "speech-cli"] {
        if Command::new(candidate)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
        {
            return Some(PathBuf::from(candidate));
        }
    }
    None
}

/// Queries `speech models --json` (if installed) and returns a map of
/// `model_id -> local_gguf_path` for models already fetched in speech.cpp's cache.
fn query_speech_cache_paths() -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();
    let Some(speech_bin) = find_speech_cli() else {
        return map;
    };
    let Ok(output) = Command::new(speech_bin).args(["models", "--json"]).output() else {
        return map;
    };
    if !output.status.success() {
        return map;
    }
    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&output.stdout) else {
        return map;
    };
    let Some(models) = json.get("models").and_then(|v| v.as_array()) else {
        return map;
    };
    for m in models {
        let Some(name) = m.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let default_type = m.get("type").and_then(|v| v.as_str()).unwrap_or("");
        let Some(files) = m.get("files").and_then(|v| v.as_array()) else {
            continue;
        };
        for f in files {
            if f.get("fetched").and_then(|v| v.as_bool()) != Some(true) {
                continue;
            }
            let Some(ftype) = f.get("type").and_then(|v| v.as_str()) else {
                continue;
            };
            let Some(path_str) = f.get("path").and_then(|v| v.as_str()) else {
                continue;
            };
            let p = PathBuf::from(path_str);
            if !p.is_file() {
                continue;
            }
            map.insert(format!("{name}:{ftype}"), p.clone());
            if ftype == default_type {
                map.insert(name.to_string(), p);
            }
        }
    }
    map
}

pub fn resolve_installed_model_path(models_dir: &Path, entry: &CatalogEntry) -> Option<PathBuf> {
    let local = model_file_path(models_dir, entry);
    if local
        .metadata()
        .map(|m| m.is_file() && m.len() > 1024 * 1024)
        .unwrap_or(false)
    {
        return Some(local);
    }
    if is_haas_ternary_entry(entry) {
        return None;
    }
    let cache = query_speech_cache_paths();
    cache.get(entry.id).cloned()
}

pub fn scan_model_cards(models_dir: &Path) -> Vec<ModelCardState> {
    let cache = query_speech_cache_paths();
    scan_model_cards_in_dir(models_dir, &cache)
}

pub fn scan_model_cards_in_dir(
    models_dir: &Path,
    cache: &HashMap<String, PathBuf>,
) -> Vec<ModelCardState> {
    DESKTOP_MODEL_CATALOG
        .iter()
        .map(|entry| {
            let local_ok = model_file_path(models_dir, entry)
                .metadata()
                .map(|m| m.is_file() && m.len() > 1024 * 1024)
                .unwrap_or(false);
            let installed =
                local_ok || (!is_haas_ternary_entry(entry) && cache.contains_key(entry.id));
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
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let part_path = models_dir.join(format!(
        ".{}.{}.{}.part",
        entry.filename,
        std::process::id(),
        seq
    ));

    let agent = ureq::AgentBuilder::new()
        .redirects(10)
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(Duration::from_secs(120))
        .build();

    let resp = agent
        .get(entry.download_url)
        .set("User-Agent", "OpenHinoVoice/1.0")
        .call()
        .map_err(|e| format!("ダウンロード接続に失敗 ({}): {e}", entry.name))?;

    let total_bytes: u64 = resp
        .header("Content-Length")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let mut reader = resp.into_reader();
    let mut file = File::create(&part_path).map_err(|e| format!("一時ファイル作成に失敗: {e}"))?;
    let mut hasher = if !entry.sha256.is_empty() {
        Some(Sha256::new())
    } else {
        None
    };
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;
    let mut last_pct: u8 = 0;
    on_progress(0);

    loop {
        let n = match reader.read(&mut buf) {
            Ok(n) => n,
            Err(e) => {
                let _ = fs::remove_file(&part_path);
                return Err(format!("ダウンロード受信エラー: {e}"));
            }
        };
        if n == 0 {
            break;
        }
        if let Err(e) = file.write_all(&buf[..n]) {
            let _ = fs::remove_file(&part_path);
            return Err(format!("書き込みエラー: {e}"));
        }
        if let Some(ref mut h) = hasher {
            h.update(&buf[..n]);
        }
        downloaded += n as u64;
        if total_bytes > 0 {
            let pct = ((downloaded.saturating_mul(100)) / total_bytes).min(100) as u8;
            if pct != last_pct {
                last_pct = pct;
                on_progress(pct);
            }
        }
    }
    if let Err(e) = file.flush() {
        let _ = fs::remove_file(&part_path);
        return Err(format!("書き込み完了処理に失敗: {e}"));
    }
    drop(file);

    if downloaded < 1024 * 1024 {
        let _ = fs::remove_file(&part_path);
        return Err(format!(
            "ダウンロードしたファイルが小さすぎます（{} bytes）。URL またはネットワークを確認してください。",
            downloaded
        ));
    }

    if let Some(hasher) = hasher {
        let actual_sha256 = format_sha256_hex(&hasher.finalize());
        if !actual_sha256.eq_ignore_ascii_case(entry.sha256) {
            let _ = fs::remove_file(&part_path);
            return Err(format!(
                "モデル「{}」の SHA-256 検証に失敗しました（ファイル破損または改ざんの可能性があります）。再度ダウンロードしてください。",
                entry.name
            ));
        }
    }

    if let Err(e) = fs::rename(&part_path, &final_path) {
        let _ = fs::remove_file(&part_path);
        return Err(format!("モデルファイル配置に失敗: {e}"));
    }
    on_progress(100);
    Ok(final_path)
}

pub struct AsrTranscription {
    pub raw_text: String,
    pub asr_ms: f32,
}

enum LoadedEngine {
    SpeechCpp(SpeechModel),
    HaasTernary(HaasTernaryEngine),
}

pub struct AsrEngineManager {
    speech_lib: Option<SpeechLibrary>,
    loaded_model_id: Option<String>,
    loaded_engine: Option<LoadedEngine>,
    streaming_session: ohv_haas_ternary::HaasStreamingSession,
    transcript_mode: TranscriptMode,
    haas_buffered_streaming: bool,
    haas_stream_config: StreamConfig,
}

impl AsrEngineManager {
    pub fn new() -> Self {
        let speech_lib = SpeechLibrary::try_load(None).ok();
        Self {
            speech_lib,
            loaded_model_id: None,
            loaded_engine: None,
            streaming_session: ohv_haas_ternary::HaasStreamingSession::new(),
            transcript_mode: TranscriptMode::Verbatim,
            haas_buffered_streaming: false,
            haas_stream_config: StreamConfig::default(),
        }
    }

    pub fn is_loaded(&self) -> bool {
        self.loaded_engine.is_some()
    }

    pub fn transcript_mode(&self) -> TranscriptMode {
        self.transcript_mode
    }

    pub fn set_transcript_mode(&mut self, mode: TranscriptMode) {
        self.transcript_mode = mode;
        let effective = match self.loaded_engine {
            Some(LoadedEngine::HaasTernary(ref mut engine)) => {
                let eff = effective_mode_for_engine(engine, mode);
                if let Err(err) = engine.set_mode(eff) {
                    eprintln!(
                        "[ohv-asr] failed to apply transcript mode {}: {err}",
                        eff.as_str()
                    );
                }
                eff
            }
            _ => mode,
        };
        self.streaming_session.set_mode(effective);
    }

    pub fn set_buffered_streaming(&mut self, enabled: bool, cfg: StreamConfig) {
        self.haas_buffered_streaming = enabled;
        self.haas_stream_config = StreamConfig {
            chunk_frames: cfg.chunk_frames.max(1),
            ..cfg
        };
    }

    pub fn configure_from_app_config(
        &mut self,
        transcript_mode: &str,
        buffered_streaming: bool,
        chunk_frames: usize,
        right_context_frames: usize,
    ) {
        let mode =
            TranscriptMode::from_str_name(transcript_mode).unwrap_or(TranscriptMode::Verbatim);
        self.set_transcript_mode(mode);
        self.set_buffered_streaming(
            buffered_streaming,
            StreamConfig {
                chunk_frames: chunk_frames.max(1),
                right_context_frames,
                ..StreamConfig::default()
            },
        );
    }

    pub fn reset_streaming(&mut self) {
        self.streaming_session.reset();
    }

    pub fn unload(&mut self) {
        self.loaded_engine = None;
        self.loaded_model_id = None;
        self.streaming_session.reset();
    }

    /// Pre-loads the active Haas native engine (e.g. when recording starts) so model
    /// load time (~250 ms) never adds to Stop-to-Paste latency.
    pub fn ensure_loaded(&mut self, model_id: &str, models_dir: &Path) -> Result<(), String> {
        let Some(entry) = find_catalog_entry(model_id) else {
            return Ok(());
        };
        let Some(path) = resolve_installed_model_path(models_dir, entry) else {
            return Ok(());
        };
        if is_haas_ternary_model(model_id, &path) {
            let needs_load = self.loaded_model_id.as_deref() != Some(model_id)
                || !matches!(self.loaded_engine, Some(LoadedEngine::HaasTernary(_)));
            if needs_load {
                self.loaded_engine = None;
                self.loaded_model_id = None;
                self.streaming_session.reset();
                let mut engine = HaasTernaryEngine::load(&path)
                    .map_err(|e| format!("Haas Ternary モデル読込失敗: {e}"))?;
                let effective = effective_mode_for_engine(&engine, self.transcript_mode);
                if let Err(err) = engine.set_mode(effective) {
                    eprintln!(
                        "[ohv-asr] failed to apply transcript mode {}: {err}",
                        effective.as_str()
                    );
                }
                self.streaming_session.set_mode(effective);
                self.loaded_engine = Some(LoadedEngine::HaasTernary(engine));
                self.loaded_model_id = Some(model_id.to_string());
            }
        }
        Ok(())
    }

    /// Incremental streaming partial transcription (commits stable pauses, decodes only
    /// the short active tail for Haas Ternary/Q4; falls back to full `transcribe` otherwise).
    pub fn transcribe_partial_streaming(
        &mut self,
        model_id: &str,
        models_dir: &Path,
        full_pcm_16k: &[f32],
    ) -> Result<AsrTranscription, String> {
        if full_pcm_16k.len() < 1600 {
            return Err("音声が短すぎます（0.1秒以上話してください）。".to_string());
        }
        let entry =
            find_catalog_entry(model_id).ok_or_else(|| format!("不明なモデル ID: {model_id}"))?;
        let Some(path) = resolve_installed_model_path(models_dir, entry) else {
            return Err(format!(
                "モデル「{}」がまだダウンロードされていません。「音声認識」からダウンロードしてください。",
                entry.name
            ));
        };
        if is_haas_ternary_model(model_id, &path) {
            self.ensure_loaded(model_id, models_dir)?;
            if let Some(LoadedEngine::HaasTernary(ref engine)) = self.loaded_engine {
                let effective = effective_mode_for_engine(engine, self.transcript_mode);
                self.streaming_session.set_mode(effective);
                let res = self
                    .streaming_session
                    .update_partial(engine, full_pcm_16k)
                    .map_err(|e| format!("Haas Ternary ストリーミング推論失敗: {e}"))?;
                return Ok(AsrTranscription {
                    raw_text: res.text.trim().to_string(),
                    asr_ms: res.elapsed_ms as f32,
                });
            }
        }
        let tail_start = full_pcm_16k.len().saturating_sub(16_000 * 10);
        self.transcribe(model_id, models_dir, &full_pcm_16k[tail_start..])
    }

    /// Finalizes a recording with near-instant Stop-to-Text latency by reusing any
    /// pause-committed prefix (and 0 ms fast path on silent trailing audio).
    pub fn finalize_streaming(
        &mut self,
        model_id: &str,
        models_dir: &Path,
        full_pcm_16k: &[f32],
    ) -> Result<AsrTranscription, String> {
        if full_pcm_16k.len() < 1600 {
            self.streaming_session.reset();
            return Err("音声が短すぎます（0.1秒以上話してください）。".to_string());
        }
        let entry =
            find_catalog_entry(model_id).ok_or_else(|| format!("不明なモデル ID: {model_id}"))?;
        let Some(path) = resolve_installed_model_path(models_dir, entry) else {
            self.streaming_session.reset();
            return Err(format!(
                "モデル「{}」がまだダウンロードされていません。「音声認識」からダウンロードしてください。",
                entry.name
            ));
        };
        if is_haas_ternary_model(model_id, &path) {
            if self.haas_buffered_streaming {
                self.streaming_session.reset();
                return self.transcribe(model_id, models_dir, full_pcm_16k);
            }
            self.ensure_loaded(model_id, models_dir)?;
            if let Some(LoadedEngine::HaasTernary(ref engine)) = self.loaded_engine {
                let effective = effective_mode_for_engine(engine, self.transcript_mode);
                self.streaming_session.set_mode(effective);
                let t0 = Instant::now();
                let res = self
                    .streaming_session
                    .finalize(engine, full_pcm_16k)
                    .map_err(|e| format!("Haas Ternary 確定推論失敗: {e}"));
                self.streaming_session.reset();
                let res = res?;
                let asr_ms = if res.elapsed_ms.is_finite() && res.elapsed_ms >= 0.0 {
                    res.elapsed_ms as f32
                } else {
                    t0.elapsed().as_secs_f32() * 1000.0
                };
                return Ok(AsrTranscription {
                    raw_text: res.text.trim().to_string(),
                    asr_ms,
                });
            }
        }
        self.streaming_session.reset();
        self.transcribe(model_id, models_dir, full_pcm_16k)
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

        let entry =
            find_catalog_entry(model_id).ok_or_else(|| format!("不明なモデル ID: {model_id}"))?;
        let Some(path) = resolve_installed_model_path(models_dir, entry) else {
            return Err(format!(
                "モデル「{}」がまだダウンロードされていません。「音声認識」からダウンロードしてください。",
                entry.name
            ));
        };

        // 0. Native pure-Rust Haas Ternary/Q4 backend (v1.0 & v1.5, independent of speech.cpp)
        if is_haas_ternary_model(model_id, &path) {
            let needs_load = self.loaded_model_id.as_deref() != Some(model_id)
                || !matches!(self.loaded_engine, Some(LoadedEngine::HaasTernary(_)));
            if needs_load {
                self.loaded_engine = None;
                self.loaded_model_id = None;
                let mut engine = HaasTernaryEngine::load(&path)
                    .map_err(|e| format!("Haas Ternary モデル読込失敗: {e}"))?;
                let effective = effective_mode_for_engine(&engine, self.transcript_mode);
                if let Err(err) = engine.set_mode(effective) {
                    eprintln!(
                        "[ohv-asr] failed to apply transcript mode {}: {err}",
                        effective.as_str()
                    );
                }
                self.streaming_session.set_mode(effective);
                self.loaded_engine = Some(LoadedEngine::HaasTernary(engine));
                self.loaded_model_id = Some(model_id.to_string());
            }
            if let Some(LoadedEngine::HaasTernary(ref mut engine)) = self.loaded_engine {
                let effective = effective_mode_for_engine(engine, self.transcript_mode);
                let t0 = Instant::now();
                let res = if self.haas_buffered_streaming {
                    engine
                        .transcribe_buffered_streaming(pcm_16k, self.haas_stream_config, effective)
                        .map_err(|e| format!("Haas バッファ付きストリーミング推論失敗: {e}"))?
                } else {
                    engine
                        .transcribe_with_mode(pcm_16k, effective)
                        .map_err(|e| format!("Haas Ternary 推論失敗: {e}"))?
                };
                let asr_ms = if res.elapsed_ms.is_finite() && res.elapsed_ms > 0.0 {
                    res.elapsed_ms as f32
                } else {
                    t0.elapsed().as_secs_f32() * 1000.0
                };
                return Ok(AsrTranscription {
                    raw_text: res.text.trim().to_string(),
                    asr_ms,
                });
            }
        }

        // 1. Direct in-process speech.cpp C-API 4.x (`libspeech.so.4` / `speech.dll`)
        if let Some(ref lib) = self.speech_lib {
            let needs_load = self.loaded_model_id.as_deref() != Some(model_id)
                || !matches!(self.loaded_engine, Some(LoadedEngine::SpeechCpp(_)));
            if needs_load {
                self.loaded_engine = None;
                self.loaded_model_id = None;
                let model = lib
                    .load_model(&path, &LoadParams::default())
                    .map_err(|e| format!("speech.cpp モデル読込失敗: {e}"))?;
                self.loaded_engine = Some(LoadedEngine::SpeechCpp(model));
                self.loaded_model_id = Some(model_id.to_string());
            }
            if let Some(LoadedEngine::SpeechCpp(ref model)) = self.loaded_engine {
                let t0 = Instant::now();
                let mut opts = TranscribeOptions {
                    language: Some("ja".to_string()),
                    ..Default::default()
                };
                if model.capabilities().supports_transcript_mode
                    || is_haas_v15_speech_cpp_model(model_id)
                {
                    opts.transcript_mode = Some(self.transcript_mode.as_str().to_string());
                }
                let res = model
                    .transcribe(pcm_16k, 16_000, &opts)
                    .map_err(|e| format!("speech.cpp 推論失敗: {e}"))?;
                return Ok(AsrTranscription {
                    raw_text: res.text.trim().to_string(),
                    asr_ms: t0.elapsed().as_secs_f32() * 1000.0,
                });
            }
        }

        // 2. Fallback: installed `speech` CLI
        transcribe_via_cli(&path, pcm_16k)
    }
}

fn transcribe_via_cli(model_path: &Path, pcm_16k: &[f32]) -> Result<AsrTranscription, String> {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let wav_path = std::env::temp_dir().join(format!(
        "ohv_utt_{}_{}_{}.wav",
        std::process::id(),
        stamp,
        seq
    ));
    write_wav_16k_mono(&wav_path, pcm_16k)?;

    let t0 = Instant::now();
    if let Some(speech_bin) = find_speech_cli() {
        let out = Command::new(speech_bin)
            .args([
                "transcribe",
                "--model",
                &model_path.to_string_lossy(),
                &wav_path.to_string_lossy(),
            ])
            .output();
        let _ = fs::remove_file(&wav_path);
        match out {
            Ok(output) if output.status.success() => {
                let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
                return Ok(AsrTranscription {
                    raw_text: text,
                    asr_ms: t0.elapsed().as_secs_f32() * 1000.0,
                });
            }
            Ok(output) => {
                let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(format!("speech 実行エラー: {err}"));
            }
            Err(e) => return Err(format!("speech 起動エラー: {e}")),
        }
    }

    let _ = fs::remove_file(&wav_path);
    Err(
        "speech.cpp エンジンが見つかりません（libspeech または speech コマンドが必要です）。"
            .to_string(),
    )
}

pub fn write_wav_16k_mono(path: &Path, pcm: &[f32]) -> Result<(), String> {
    let mut f = File::create(path).map_err(|e| format!("一時WAV作成に失敗: {e}"))?;
    let data_bytes = (pcm.len().saturating_mul(2)).min(u32::MAX as usize - 36) as u32;
    let riff_size = 36 + data_bytes;
    let sample_rate: u32 = 16_000;
    let byte_rate: u32 = sample_rate * 2;

    f.write_all(b"RIFF").map_err(|e| e.to_string())?;
    f.write_all(&riff_size.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    f.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&sample_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&byte_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&2u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(&16u16.to_le_bytes())
        .map_err(|e| e.to_string())?;
    f.write_all(b"data").map_err(|e| e.to_string())?;
    f.write_all(&data_bytes.to_le_bytes())
        .map_err(|e| e.to_string())?;

    for &s in pcm.iter().take((data_bytes / 2) as usize) {
        let clean = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let i = (clean * i16::MAX as f32) as i16;
        f.write_all(&i.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v15_catalog_entries_present_with_distinct_filenames_and_routing() {
        let v10 = find_catalog_entry(HAAS_TERNARY_MODEL_ID).expect("v1.0 ternary entry");
        let v15t = find_catalog_entry(HAAS_V15_TERNARY_MODEL_ID).expect("v1.5 ternary entry");
        let v15q = find_catalog_entry(HAAS_V15_Q4_MODEL_ID).expect("v1.5 q4 entry");

        assert!(is_haas_ternary_entry(v10));
        assert!(is_haas_ternary_entry(v15t));
        assert!(is_haas_ternary_entry(v15q));
        assert!(is_haas_ternary_model(
            HAAS_V15_TERNARY_MODEL_ID,
            Path::new("model.bin")
        ));
        assert!(is_haas_ternary_model(
            HAAS_V15_Q4_MODEL_ID,
            Path::new("model.bin")
        ));

        assert_ne!(v10.filename, v15t.filename);
        assert_ne!(v10.filename, v15q.filename);
        assert_ne!(v15t.filename, v15q.filename);
        assert!(v15t.recommended);
        assert!(v15q.recommended);

        for id in [
            HAAS_V15_TERNARY_MODEL_ID,
            HAAS_V15_Q4_MODEL_ID,
            "haas-ja-v1.5:q4_k",
            "haas-ja-v1.5:q5_k",
            "haas-ja-v1.5:q6_k",
            "haas-ja-v1.5",
            "haas-ja-v1.5:f16",
        ] {
            let entry = find_catalog_entry(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(entry.sha256.len(), 64, "invalid sha256 length for {id}");
            assert!(
                entry.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "non-hex sha256 for {id}"
            );
        }

        assert!(is_haas_v15_speech_cpp_model("haas-ja-v1.5"));
        assert!(is_haas_v15_speech_cpp_model("haas-ja-v1.5:q4_k"));
        assert!(!is_haas_v15_speech_cpp_model("haas-ja-v1.0:q4_k"));
        assert!(!is_haas_v15_speech_cpp_model(HAAS_V15_TERNARY_MODEL_ID));
    }
}
