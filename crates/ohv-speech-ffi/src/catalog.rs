//! Unified OpenHinoVoice v1.0 ASR & VAD model catalog (`Haas-ja-v1.0-Ternary` + `speech.cpp` v0.18.1).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelFormat {
    SafetensorsTernary,
    Gguf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTask {
    AsrJapanese,
    Vad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RuntimeBackend {
    OhvHaasTernaryNative,
    SpeechCppFfi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Quantization {
    TernaryBase3,
    Q4K,
    Q5K,
    Q6K,
    Q80,
    F32,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelCatalogEntry {
    pub id: &'static str,
    pub display_name: &'static str,
    pub backend: RuntimeBackend,
    pub format: ModelFormat,
    pub task: ModelTask,
    pub quant: Quantization,
    pub disk_mib: f32,
    pub ram_mib: f32,
    pub supports_keywords: bool,
    pub recommended_default: bool,
    pub license: &'static str,
}

pub const V1_MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        id: "haas-ja-v1.0-ternary",
        display_name: "Haas-ja-v1.0-Ternary (StudioYebisu)",
        backend: RuntimeBackend::OhvHaasTernaryNative,
        format: ModelFormat::SafetensorsTernary,
        task: ModelTask::AsrJapanese,
        quant: Quantization::TernaryBase3,
        disk_mib: 166.5,
        ram_mib: 205.0,
        supports_keywords: false,
        recommended_default: true,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-q4_k",
        display_name: "Haas-ja-v1.0 (Q4_K / speech.cpp)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q4K,
        disk_mib: 430.0,
        ram_mib: 680.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-q5_k",
        display_name: "Haas-ja-v1.0 (Q5_K / speech.cpp)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q5K,
        disk_mib: 510.0,
        ram_mib: 760.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-q6_k",
        display_name: "Haas-ja-v1.0 (Q6_K / speech.cpp)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q6K,
        disk_mib: 585.0,
        ram_mib: 840.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-q8_0",
        display_name: "Haas-ja-v1.0 (Q8_0 / speech.cpp)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q80,
        disk_mib: 690.0,
        ram_mib: 960.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-dialogue-q4_k",
        display_name: "Haas-ja-v1.0-dialogue (Q4_K)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q4K,
        disk_mib: 430.0,
        ram_mib: 680.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.0-dialogue-q8_0",
        display_name: "Haas-ja-v1.0-dialogue (Q8_0)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q80,
        disk_mib: 690.0,
        ram_mib: 960.0,
        supports_keywords: true,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "kanaria-v1.0",
        display_name: "Kanaria-v1.0 (超軽量 280MB)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q80,
        disk_mib: 280.0,
        ram_mib: 450.0,
        supports_keywords: false,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "reazonspeech-v2",
        display_name: "ReazonSpeech-v2 (speech.cpp)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q80,
        disk_mib: 590.0,
        ram_mib: 850.0,
        supports_keywords: false,
        recommended_default: false,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "silero-vad-v6.2",
        display_name: "Silero VAD v6.2 (1.2MB 音声区間検出)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::Vad,
        quant: Quantization::F32,
        disk_mib: 1.2,
        ram_mib: 6.0,
        supports_keywords: false,
        recommended_default: true,
        license: "MIT",
    },
];
