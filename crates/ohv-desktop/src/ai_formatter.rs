//! Generic AI transcript formatting client supporting any OpenAI-compatible API,
//! Anthropic-compatible API, and Sign in with ChatGPT, plus live `/models` discovery.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::chatgpt_auth;
use crate::storage::FormatConfig;

const SYSTEM_PROMPT: &str = "あなたは日本語音声認識の後処理エンジンです。\
入力された話し言葉のテキストに適切な句読点を補い、\
「えー」「あのー」「えっと」などの不要なフィラーを取り除き、\
明らかな同音異義語の誤変換だけを自然な日本語に整えてください。\
意味を変えたり、説明や前置きを付け加えたりせず、整形後のテキストのみを出力してください。";

#[derive(Debug, Clone)]
pub struct AiFormatOutcome {
    pub text: String,
    pub warning: Option<String>,
}

fn build_agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout_read(Duration::from_secs(15))
        .timeout_write(Duration::from_secs(5))
        .build()
}

fn call_openai_compat(cfg: &FormatConfig, input: &str) -> Result<String, String> {
    let base = cfg.base_url.trim().trim_end_matches('/');
    if base.is_empty() {
        return Err("Base URL が未設定です".to_string());
    }
    let model = cfg.model.trim();
    if model.is_empty() {
        return Err("モデル名が未設定です".to_string());
    }

    let url = if base.ends_with("/chat/completions") {
        base.to_string()
    } else {
        format!("{base}/chat/completions")
    };

    let agent = build_agent();
    let mut req = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .set("Accept", "application/json");

    let api_key = cfg.api_key.trim();
    if !api_key.is_empty() {
        req = req.set("Authorization", &format!("Bearer {api_key}"));
    }

    let payload = json!({
        "model": model,
        "temperature": 0.1,
        "messages": [
            { "role": "system", "content": SYSTEM_PROMPT },
            { "role": "user", "content": input }
        ]
    });

    let body_str = serde_json::to_string(&payload)
        .map_err(|e| format!("リクエスト JSON の生成に失敗しました: {e}"))?;

    let resp = match req.send_string(&body_str) {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            let snippet: String = body.chars().take(160).collect();
            return Err(format!("API エラー HTTP {code}: {snippet}"));
        }
        Err(ureq::Error::Transport(t)) => {
            return Err(format!("接続エラー ({url}): {t}"));
        }
    };

    let resp_text = resp
        .into_string()
        .map_err(|e| format!("レスポンスの読み取りに失敗しました: {e}"))?;
    let json: Value = serde_json::from_str(&resp_text)
        .map_err(|e| format!("レスポンス JSON の解析に失敗しました: {e}"))?;

    let content = json
        .pointer("/choices/0/message/content")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "API レスポンスに整形結果が含まれていませんでした".to_string())?;

    Ok(content.to_string())
}

fn call_anthropic(cfg: &FormatConfig, input: &str) -> Result<String, String> {
    let base = cfg.base_url.trim().trim_end_matches('/');
    let base = if base.is_empty() {
        "https://api.anthropic.com/v1"
    } else {
        base
    };
    let model = cfg.model.trim();
    if model.is_empty() {
        return Err("モデル名が未設定です".to_string());
    }
    let api_key = cfg.api_key.trim();
    if api_key.is_empty() {
        return Err("API キーが未設定です".to_string());
    }

    let url = if base.ends_with("/messages") {
        base.to_string()
    } else {
        format!("{base}/messages")
    };

    let agent = build_agent();
    let req = agent
        .post(&url)
        .set("Content-Type", "application/json")
        .set("x-api-key", api_key)
        .set("anthropic-version", "2023-06-01");

    let payload = json!({
        "model": model,
        "max_tokens": 1024,
        "temperature": 0.1,
        "system": SYSTEM_PROMPT,
        "messages": [
            { "role": "user", "content": input }
        ]
    });

    let body_str = serde_json::to_string(&payload)
        .map_err(|e| format!("リクエスト JSON の生成に失敗しました: {e}"))?;

    let resp = match req.send_string(&body_str) {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let body = r.into_string().unwrap_or_default();
            let snippet: String = body.chars().take(160).collect();
            return Err(format!("Anthropic API エラー HTTP {code}: {snippet}"));
        }
        Err(ureq::Error::Transport(t)) => {
            return Err(format!("接続エラー ({url}): {t}"));
        }
    };

    let resp_text = resp
        .into_string()
        .map_err(|e| format!("レスポンスの読み取りに失敗しました: {e}"))?;
    let json: Value = serde_json::from_str(&resp_text)
        .map_err(|e| format!("レスポンス JSON の解析に失敗しました: {e}"))?;

    let content = json
        .pointer("/content/0/text")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "API レスポンスに整形結果が含まれていませんでした".to_string())?;

    Ok(content.to_string())
}

/// Fetches available models from the configured endpoint (`GET /models`).
pub fn fetch_models(cfg: &FormatConfig) -> Result<Vec<(String, String)>, String> {
    match cfg.provider.as_str() {
        "local-tier0" => Ok(Vec::new()),
        "chatgpt" => chatgpt_auth::list_models(),
        "openai-compat" => {
            let base = cfg.base_url.trim().trim_end_matches('/');
            if base.is_empty() {
                return Err("Base URL を入力するとモデル一覧を自動取得できます".to_string());
            }
            let base_root = base
                .strip_suffix("/chat/completions")
                .unwrap_or(base)
                .trim_end_matches('/');
            let url = format!("{base_root}/models");
            let mut req = build_agent().get(&url).set("Accept", "application/json");
            let api_key = cfg.api_key.trim();
            if !api_key.is_empty() {
                req = req.set("Authorization", &format!("Bearer {api_key}"));
            }
            let resp = req.call().map_err(|e| match e {
                ureq::Error::Status(code, r) => {
                    let body = r.into_string().unwrap_or_default();
                    let snippet: String = body.chars().take(140).collect();
                    format!("モデル一覧取得エラー HTTP {code}: {snippet}")
                }
                ureq::Error::Transport(t) => format!("モデル一覧に接続できません ({url}): {t}"),
            })?;
            let text = resp.into_string().map_err(|e| e.to_string())?;
            let json: Value = serde_json::from_str(&text)
                .map_err(|e| format!("モデル一覧 JSON の解析失敗: {e}"))?;
            parse_model_list(&json)
        }
        "anthropic" => {
            let base = cfg.base_url.trim().trim_end_matches('/');
            let base = if base.is_empty() {
                "https://api.anthropic.com/v1"
            } else {
                base.strip_suffix("/messages")
                    .unwrap_or(base)
                    .trim_end_matches('/')
            };
            let api_key = cfg.api_key.trim();
            if api_key.is_empty() {
                return Err("API キーを入力するとモデル一覧を自動取得できます".to_string());
            }
            let url = format!("{base}/models");
            let resp = build_agent()
                .get(&url)
                .set("x-api-key", api_key)
                .set("anthropic-version", "2023-06-01")
                .set("Accept", "application/json")
                .call()
                .map_err(|e| match e {
                    ureq::Error::Status(code, r) => {
                        let body = r.into_string().unwrap_or_default();
                        let snippet: String = body.chars().take(140).collect();
                        format!("モデル一覧取得エラー HTTP {code}: {snippet}")
                    }
                    ureq::Error::Transport(t) => format!("モデル一覧に接続できません ({url}): {t}"),
                })?;
            let text = resp.into_string().map_err(|e| e.to_string())?;
            let json: Value = serde_json::from_str(&text)
                .map_err(|e| format!("モデル一覧 JSON の解析失敗: {e}"))?;
            parse_model_list(&json)
        }
        other => Err(format!("未対応のプロバイダーです: {other}")),
    }
}

fn parse_model_list(json: &Value) -> Result<Vec<(String, String)>, String> {
    let mut items: Vec<(String, String)> = Vec::new();
    if let Some(arr) = json["data"].as_array() {
        for m in arr {
            if let Some(id) = m["id"].as_str() {
                let label = m["display_name"]
                    .as_str()
                    .or_else(|| m["name"].as_str())
                    .filter(|s| !s.is_empty() && *s != id)
                    .map(|name| format!("{id} ({name})"))
                    .unwrap_or_else(|| id.to_string());
                items.push((id.to_string(), label));
            }
        }
    } else if let Some(arr) = json["models"].as_array() {
        for m in arr {
            if let Some(id) = m["id"]
                .as_str()
                .or_else(|| m["slug"].as_str())
                .or_else(|| m["name"].as_str())
            {
                let label = m["display_name"].as_str().unwrap_or(id).to_string();
                items.push((id.to_string(), label));
            }
        }
    }
    items.sort_by(|a, b| a.0.cmp(&b.0));
    items.dedup_by(|a, b| a.0 == b.0);
    if items.is_empty() {
        Err("利用可能なモデルが 0 件でした（モデル名を手動入力してください）".to_string())
    } else {
        Ok(items)
    }
}

/// Applies external AI formatting when configured; falls back cleanly to `tier0_text` on error.
pub fn format_transcript(cfg: &FormatConfig, tier0_text: &str) -> AiFormatOutcome {
    if tier0_text.trim().is_empty() {
        return AiFormatOutcome {
            text: String::new(),
            warning: None,
        };
    }

    match cfg.provider.as_str() {
        "openai-compat" => match call_openai_compat(cfg, tier0_text) {
            Ok(text) => AiFormatOutcome {
                text,
                warning: None,
            },
            Err(err) => AiFormatOutcome {
                text: tier0_text.to_string(),
                warning: Some(format!(
                    "AI 整形に失敗したため内蔵ルール整形を使用しました: {err}"
                )),
            },
        },
        "anthropic" => match call_anthropic(cfg, tier0_text) {
            Ok(text) => AiFormatOutcome {
                text,
                warning: None,
            },
            Err(err) => AiFormatOutcome {
                text: tier0_text.to_string(),
                warning: Some(format!(
                    "AI 整形に失敗したため内蔵ルール整形を使用しました: {err}"
                )),
            },
        },
        "chatgpt" => {
            match chatgpt_auth::format_text(&cfg.model, SYSTEM_PROMPT, tier0_text, cfg.fast) {
                Ok(text) => AiFormatOutcome {
                    text,
                    warning: None,
                },
                Err(err) => AiFormatOutcome {
                    text: tier0_text.to_string(),
                    warning: Some(format!(
                        "ChatGPT 整形に失敗したため内蔵ルール整形を使用しました: {err}"
                    )),
                },
            }
        }
        _ => AiFormatOutcome {
            text: tier0_text.to_string(),
            warning: None,
        },
    }
}

/// Runs a live round-trip connection test against the configured AI formatting provider.
pub fn test_connection(cfg: &FormatConfig) -> Result<String, String> {
    match cfg.provider.as_str() {
        "local-tier0" => Ok("内蔵ルール整形（LLM なし・オフライン）は常時利用可能です".to_string()),
        "chatgpt" => {
            let t0 = Instant::now();
            let sample = chatgpt_auth::format_text(
                &cfg.model,
                SYSTEM_PROMPT,
                "えーと こんにちは てすと です",
                cfg.fast,
            )?;
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            Ok(format!(
                "ChatGPT 接続成功 ({:.0}ms · モデル {}) — 出力例: 「{}」",
                ms,
                cfg.model.trim(),
                sample
            ))
        }
        "openai-compat" => {
            let t0 = Instant::now();
            let sample = call_openai_compat(cfg, "えーと こんにちは てすと です")?;
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            Ok(format!(
                "接続成功 ({:.0}ms · モデル {}) — 出力例: 「{}」",
                ms,
                cfg.model.trim(),
                sample
            ))
        }
        "anthropic" => {
            let t0 = Instant::now();
            let sample = call_anthropic(cfg, "えーと こんにちは てすと です")?;
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            Ok(format!(
                "Anthropic 互換 API 接続成功 ({:.0}ms · モデル {}) — 出力例: 「{}」",
                ms,
                cfg.model.trim(),
                sample
            ))
        }
        other => Err(format!("未対応のプロバイダーです: {other}")),
    }
}
