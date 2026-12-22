//! Unified OpenHinoVoice v1.0/v1.5 ASR & VAD model catalog
//! (`Haas-ja-v1.0/v1.5` native Ternary/Q4 + `speech.cpp` v0.18.1–v0.20.0+).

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
    Q4,
    Q4K,
    Q5K,
    Q6K,
    Q80,
    F16,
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
    pub supports_transcript_mode: bool,
    pub supports_focus_mode: bool,
    pub supports_buffered_streaming: bool,
    pub recommended_default: bool,
    pub min_speech_cpp_version: Option<&'static str>,
    pub license: &'static str,
}

pub const V1_MODEL_CATALOG: &[ModelCatalogEntry] = &[
    ModelCatalogEntry {
        id: "haas-ja-v1.5-ternary",
        display_name: "Haas-ja-v1.5-Ternary (StudioYebisu)",
        backend: RuntimeBackend::OhvHaasTernaryNative,
        format: ModelFormat::SafetensorsTernary,
        task: ModelTask::AsrJapanese,
        quant: Quantization::TernaryBase3,
        disk_mib: 168.1,
        ram_mib: 210.0,
        supports_keywords: false,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: true,
        min_speech_cpp_version: None,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-q4",
        display_name: "Haas-ja-v1.5-Q4 (StudioYebisu)",
        backend: RuntimeBackend::OhvHaasTernaryNative,
        format: ModelFormat::SafetensorsTernary,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q4,
        disk_mib: 322.9,
        ram_mib: 380.0,
        supports_keywords: false,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: None,
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-q4_k",
        display_name: "Haas-ja-v1.5 (Q4_K / speech.cpp 0.20.0+)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q4K,
        disk_mib: 361.8,
        ram_mib: 610.0,
        supports_keywords: true,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: Some("0.20.0"),
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-q5_k",
        display_name: "Haas-ja-v1.5 (Q5_K / speech.cpp 0.20.0+)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q5K,
        disk_mib: 434.4,
        ram_mib: 690.0,
        supports_keywords: true,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: Some("0.20.0"),
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-q6_k",
        display_name: "Haas-ja-v1.5 (Q6_K / speech.cpp 0.20.0+)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q6K,
        disk_mib: 511.5,
        ram_mib: 770.0,
        supports_keywords: true,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: Some("0.20.0"),
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-q8_0",
        display_name: "Haas-ja-v1.5 (Q8_0 / speech.cpp 0.20.0+)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::Q80,
        disk_mib: 652.2,
        ram_mib: 920.0,
        supports_keywords: true,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: Some("0.20.0"),
        license: "Apache-2.0",
    },
    ModelCatalogEntry {
        id: "haas-ja-v1.5-f16",
        display_name: "Haas-ja-v1.5 (F16 / speech.cpp 0.20.0+)",
        backend: RuntimeBackend::SpeechCppFfi,
        format: ModelFormat::Gguf,
        task: ModelTask::AsrJapanese,
        quant: Quantization::F16,
        disk_mib: 1202.2,
        ram_mib: 1520.0,
        supports_keywords: true,
        supports_transcript_mode: true,
        supports_focus_mode: true,
        supports_buffered_streaming: true,
        recommended_default: false,
        min_speech_cpp_version: Some("0.20.0"),
        license: "Apache-2.0",
    },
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: false,
        min_speech_cpp_version: None,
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
        supports_transcript_mode: false,
        supports_focus_mode: false,
        supports_buffered_streaming: false,
        recommended_default: true,
        min_speech_cpp_version: None,
        license: "MIT",
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalog_ids_are_unique_and_sizes_positive() {
        let mut seen = HashSet::new();
        for entry in V1_MODEL_CATALOG {
            assert!(seen.insert(entry.id), "duplicate catalog id: {}", entry.id);
            assert!(
                entry.disk_mib > 0.0,
                "non-positive disk_mib for {}",
                entry.id
            );
            assert!(
                entry.ram_mib >= entry.disk_mib,
                "ram_mib < disk_mib for {}",
                entry.id
            );
            assert!(!entry.license.is_empty(), "empty license for {}", entry.id);
        }
    }

    #[test]
    fn exactly_one_recommended_asr_default_is_v15_ternary() {
        let asr_defaults: Vec<&str> = V1_MODEL_CATALOG
            .iter()
            .filter(|e| e.task == ModelTask::AsrJapanese && e.recommended_default)
            .map(|e| e.id)
            .collect();
        assert_eq!(asr_defaults, vec!["haas-ja-v1.5-ternary"]);

        let vad_defaults: Vec<&str> = V1_MODEL_CATALOG
            .iter()
            .filter(|e| e.task == ModelTask::Vad && e.recommended_default)
            .map(|e| e.id)
            .collect();
        assert_eq!(vad_defaults, vec!["silero-vad-v6.2"]);
    }

    #[test]
    fn v15_entries_carry_expected_capabilities_and_backend_constraints() {
        let v15_ids = [
            "haas-ja-v1.5-ternary",
            "haas-ja-v1.5-q4",
            "haas-ja-v1.5-q4_k",
            "haas-ja-v1.5-q5_k",
            "haas-ja-v1.5-q6_k",
            "haas-ja-v1.5-q8_0",
            "haas-ja-v1.5-f16",
        ];
        for id in v15_ids {
            let entry = V1_MODEL_CATALOG
                .iter()
                .find(|e| e.id == id)
                .unwrap_or_else(|| panic!("missing catalog entry {id}"));
            assert!(
                entry.supports_transcript_mode,
                "{id} missing transcript_mode"
            );
            assert!(entry.supports_focus_mode, "{id} missing focus_mode");
            assert!(
                entry.supports_buffered_streaming,
                "{id} missing buffered_streaming"
            );
            assert_eq!(entry.license, "Apache-2.0");
            match entry.backend {
                RuntimeBackend::OhvHaasTernaryNative => {
                    assert_eq!(entry.format, ModelFormat::SafetensorsTernary);
                    assert!(!entry.supports_keywords);
                    assert_eq!(entry.min_speech_cpp_version, None);
                }
                RuntimeBackend::SpeechCppFfi => {
                    assert_eq!(entry.format, ModelFormat::Gguf);
                    assert!(entry.supports_keywords);
                    assert_eq!(entry.min_speech_cpp_version, Some("0.20.0"));
                }
            }
        }

        // Quantization enum values for v1.5 Q4 and F16
        let q4 = V1_MODEL_CATALOG
            .iter()
            .find(|e| e.id == "haas-ja-v1.5-q4")
            .unwrap();
        assert_eq!(q4.quant, Quantization::Q4);
        assert!((q4.disk_mib - 322.9).abs() < f32::EPSILON);

        let f16 = V1_MODEL_CATALOG
            .iter()
            .find(|e| e.id == "haas-ja-v1.5-f16")
            .unwrap();
        assert_eq!(f16.quant, Quantization::F16);
        assert!((f16.disk_mib - 1202.2).abs() < f32::EPSILON);
    }

    #[test]
    fn v10_entries_remain_present_for_backwards_compatibility() {
        for id in [
            "haas-ja-v1.0-ternary",
            "haas-ja-v1.0-q4_k",
            "haas-ja-v1.0-q5_k",
            "haas-ja-v1.0-q6_k",
            "haas-ja-v1.0-q8_0",
            "haas-ja-v1.0-dialogue-q4_k",
            "haas-ja-v1.0-dialogue-q8_0",
            "kanaria-v1.0",
            "reazonspeech-v2",
            "silero-vad-v6.2",
        ] {
            let entry = V1_MODEL_CATALOG
                .iter()
                .find(|e| e.id == id)
                .unwrap_or_else(|| panic!("missing legacy catalog entry {id}"));
            assert!(!entry.supports_transcript_mode);
            assert!(!entry.supports_focus_mode);
            assert!(!entry.supports_buffered_streaming);
            assert_eq!(entry.min_speech_cpp_version, None);
        }
    }
}
