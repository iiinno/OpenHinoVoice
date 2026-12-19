//! Minimal local-first stdio MCP server (`openhinovoice --mcp`).
//!
//! Zero extra dependencies, zero background daemon, zero database:
//! - Reads dictation history directly from `archive.jsonl` (falling back to `history.json`).
//! - Searches in memory using substring + Japanese character-bigram scoring.
//! - Writes custom vocabulary terms directly to `dictionary.json` (applied by Tier-0 lexicon).

use std::io::{self, BufRead, Write};

use serde::Serialize;
use serde_json::{json, Value};

use crate::storage::{unix_now_secs, AppPaths, ArchiveEntry};

const MCP_PROTOCOL_VERSION: &str = "2024-11-05";
const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 100;

#[derive(Debug, Clone, Serialize)]
struct SearchHit {
    ts: u64,
    time: String,
    text: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    model: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    app: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    title: String,
    score: u32,
}

fn char_bigrams(text: &str) -> Vec<(char, char)> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() < 2 {
        return Vec::new();
    }
    chars.windows(2).map(|w| (w[0], w[1])).collect()
}

fn score_entry(entry: &ArchiveEntry, query_lower: &str) -> u32 {
    if query_lower.is_empty() {
        return 1;
    }
    let haystack = format!(
        "{}\n{}\n{}",
        entry.text.to_lowercase(),
        entry.app.to_lowercase(),
        entry.title.to_lowercase()
    );
    let mut score = 0u32;
    for token in query_lower.split_whitespace() {
        if token.is_empty() {
            continue;
        }
        if haystack.contains(token) {
            score += 10 + token.chars().count() as u32;
        }
        for (a, b) in char_bigrams(token) {
            let mut pat = String::with_capacity(a.len_utf8() + b.len_utf8());
            pat.push(a);
            pat.push(b);
            if haystack.contains(&pat) {
                score += 2;
            }
        }
    }
    score
}

pub fn search_dictations(
    paths: &AppPaths,
    query: Option<&str>,
    since_hours: Option<f64>,
    app_filter: Option<&str>,
    limit: Option<usize>,
) -> Vec<SearchHit> {
    let query_lower = query.unwrap_or("").trim().to_lowercase();
    let app_lower = app_filter.unwrap_or("").trim().to_lowercase();
    let max_items = limit.unwrap_or(DEFAULT_LIMIT).clamp(1, MAX_LIMIT);
    let cutoff_ts = since_hours.and_then(|hours| {
        if !hours.is_finite() || hours <= 0.0 {
            return None;
        }
        let delta = (hours * 3600.0).round() as u64;
        Some(unix_now_secs().saturating_sub(delta))
    });

    let mut hits: Vec<SearchHit> = paths
        .load_archive_entries()
        .into_iter()
        .filter(|entry| {
            if let Some(cutoff) = cutoff_ts {
                if entry.ts < cutoff {
                    return false;
                }
            }
            if !app_lower.is_empty()
                && !entry.app.to_lowercase().contains(&app_lower)
                && !entry.title.to_lowercase().contains(&app_lower)
            {
                return false;
            }
            true
        })
        .filter_map(|entry| {
            let score = score_entry(&entry, &query_lower);
            if score == 0 {
                return None;
            }
            Some(SearchHit {
                ts: entry.ts,
                time: entry.time,
                text: entry.text,
                model: entry.model,
                app: entry.app,
                title: entry.title,
                score,
            })
        })
        .collect();

    if query_lower.is_empty() {
        hits.sort_by(|a, b| b.ts.cmp(&a.ts));
    } else {
        hits.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.ts.cmp(&a.ts)));
    }
    hits.truncate(max_items);
    hits
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "search_dictations",
            "description": "Search or list local OpenHinoVoice dictation history stored on this device. Omit query to return the most recent entries.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Optional keywords to search across transcripts, app names, and window titles."
                    },
                    "since_hours": {
                        "type": "number",
                        "description": "Optional time filter: only return entries from the last N hours."
                    },
                    "app": {
                        "type": "string",
                        "description": "Optional case-insensitive filter on app name or window title."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "description": "Maximum number of entries to return (default 20)."
                    }
                }
            }
        },
        {
            "name": "add_dictionary_term",
            "description": "Add or update a custom vocabulary term in the local OpenHinoVoice dictionary (dictionary.json). When reading is provided, Tier-0 formatting replaces reading with term on future sessions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Preferred canonical spelling to keep or substitute."
                    },
                    "reading": {
                        "type": "string",
                        "description": "Optional misrecognized text or reading to replace with term."
                    }
                },
                "required": ["term"]
            }
        }
    ])
}

fn rpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message,
        }
    })
}

fn tool_text_result(payload: &Value, is_error: bool) -> Value {
    json!({
        "content": [
            {
                "type": "text",
                "text": serde_json::to_string_pretty(payload).unwrap_or_else(|_| "{}".to_string()),
            }
        ],
        "isError": is_error,
    })
}

fn handle_tools_call(paths: &AppPaths, id: Value, params: &Value) -> Value {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("");
    let args = params.get("arguments").unwrap_or(&Value::Null);

    match name {
        "search_dictations" => {
            let query = args.get("query").and_then(Value::as_str);
            let since_hours = args.get("since_hours").and_then(Value::as_f64);
            let app = args.get("app").and_then(Value::as_str);
            let limit = args
                .get("limit")
                .and_then(Value::as_u64)
                .map(|n| n as usize);
            let hits = search_dictations(paths, query, since_hours, app, limit);
            let payload = json!({
                "count": hits.len(),
                "entries": hits,
            });
            rpc_result(id, tool_text_result(&payload, false))
        }
        "add_dictionary_term" => {
            let term = args.get("term").and_then(Value::as_str).unwrap_or("");
            let reading = args.get("reading").and_then(Value::as_str).unwrap_or("");
            match paths.upsert_dictionary_term(term, reading) {
                Ok(entry) => {
                    let payload = json!({
                        "saved": true,
                        "entry": entry,
                        "dictionary_file": paths.dictionary_file.display().to_string(),
                    });
                    rpc_result(id, tool_text_result(&payload, false))
                }
                Err(err) => {
                    let payload = json!({
                        "saved": false,
                        "error": err,
                    });
                    rpc_result(id, tool_text_result(&payload, true))
                }
            }
        }
        other => rpc_error(id, -32602, &format!("unknown tool: {other}")),
    }
}

/// Processes a single JSON-RPC 2.0 line for MCP stdio transport.
/// Returns `None` for notifications (requests without `id`) or blank lines.
pub fn handle_json_rpc_line(paths: &AppPaths, line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req: Value = match serde_json::from_str(trimmed) {
        Ok(v) => v,
        Err(err) => {
            return Some(rpc_error(Value::Null, -32700, &format!("parse error: {err}")).to_string());
        }
    };

    let Some(id) = req.get("id").cloned() else {
        // Notification (e.g. `notifications/initialized`) — no response per JSON-RPC 2.0.
        return None;
    };
    let method = req.get("method").and_then(Value::as_str).unwrap_or("");
    let params = req.get("params").unwrap_or(&Value::Null);

    let response = match method {
        "initialize" => rpc_result(
            id,
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": "openhinovoice",
                    "version": env!("CARGO_PKG_VERSION"),
                }
            }),
        ),
        "ping" => rpc_result(id, json!({})),
        "tools/list" => rpc_result(id, json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tools_call(paths, id, params),
        _ => rpc_error(id, -32601, &format!("method not found: {method}")),
    };

    Some(response.to_string())
}

/// Runs the blocking MCP server loop over stdin/stdout without initializing GUI or audio.
pub fn run_stdio_mcp(paths: &AppPaths) -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line in stdin.lock().lines() {
        let line = line.map_err(|e| format!("stdin read error: {e}"))?;
        if let Some(resp) = handle_json_rpc_line(paths, &line) {
            writeln!(out, "{resp}").map_err(|e| format!("stdout write error: {e}"))?;
            out.flush()
                .map_err(|e| format!("stdout flush error: {e}"))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_paths(label: &str) -> (PathBuf, AppPaths) {
        let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "ohv-mcp-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let paths = AppPaths::from_root(root.clone());
        (root, paths)
    }

    #[test]
    fn initialize_notification_and_tools_list() {
        let (root, paths) = temp_paths("handshake");

        let init = handle_json_rpc_line(
            &paths,
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#,
        )
        .expect("initialize response");
        let parsed: Value = serde_json::from_str(&init).unwrap();
        assert_eq!(parsed["id"], 1);
        assert_eq!(parsed["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
        assert_eq!(parsed["result"]["serverInfo"]["name"], "openhinovoice");

        assert!(
            handle_json_rpc_line(
                &paths,
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#
            )
            .is_none(),
            "notifications must not emit responses"
        );

        let list = handle_json_rpc_line(
            &paths,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#,
        )
        .expect("tools/list response");
        let list_val: Value = serde_json::from_str(&list).unwrap();
        let names: Vec<&str> = list_val["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert_eq!(names, vec!["search_dictations", "add_dictionary_term"]);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn search_dictations_matches_japanese_filters_and_sorts() {
        let (root, paths) = temp_paths("search");
        let now = unix_now_secs();
        paths
            .append_archive_entry(&ArchiveEntry {
                ts: now.saturating_sub(7200),
                time: "10:00:00".to_string(),
                text: "明日の午後三時から江戸川区で会議します".to_string(),
                model: "haas-ja-v1.5-ternary".to_string(),
                app: "Slack".to_string(),
                title: "general".to_string(),
            })
            .unwrap();
        paths
            .append_archive_entry(&ArchiveEntry {
                ts: now.saturating_sub(60),
                time: "12:00:00".to_string(),
                text: "OpenHinoVoiceのMCP対応を最小構成で実装する".to_string(),
                model: "haas-ja-v1.5-ternary".to_string(),
                app: "Cursor".to_string(),
                title: "OpenHinoVoice".to_string(),
            })
            .unwrap();

        let recent = search_dictations(&paths, None, None, None, Some(10));
        assert_eq!(recent.len(), 2);
        assert!(recent[0].text.contains("MCP"));

        let jp = search_dictations(&paths, Some("江戸川"), None, None, Some(10));
        assert_eq!(jp.len(), 1);
        assert_eq!(jp[0].app, "Slack");

        let by_time = search_dictations(&paths, None, Some(1.0), None, Some(10));
        assert_eq!(by_time.len(), 1);
        assert_eq!(by_time[0].app, "Cursor");

        let by_app = search_dictations(&paths, None, None, Some("slack"), Some(10));
        assert_eq!(by_app.len(), 1);
        assert!(by_app[0].text.contains("会議"));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn search_dictations_falls_back_to_history_json() {
        let (root, paths) = temp_paths("fallback");
        let item = ohv_ui_app::HistoryItem {
            timestamp: "11:11:11".to_string(),
            text: "テストの履歴データ".to_string(),
            total_ms: 42.0,
            model_id: "haas-ja-v1.0-ternary".to_string(),
        };
        paths.save_history(&[item]).unwrap();

        let hits = search_dictations(&paths, Some("履歴"), None, None, None);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].text, "テストの履歴データ");

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn add_dictionary_term_upserts_and_rejects_empty() {
        let (root, paths) = temp_paths("dict");

        let resp1 = handle_json_rpc_line(
            &paths,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"add_dictionary_term","arguments":{"term":"OpenHinoVoice","reading":"オープンヒノボイス"}}}"#,
        )
        .unwrap();
        let v1: Value = serde_json::from_str(&resp1).unwrap();
        assert_eq!(v1["result"]["isError"], false);

        let resp2 = handle_json_rpc_line(
            &paths,
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"add_dictionary_term","arguments":{"term":"OpenHinoVoice","reading":"おーぷんひのぼいす"}}}"#,
        )
        .unwrap();
        let v2: Value = serde_json::from_str(&resp2).unwrap();
        assert_eq!(v2["result"]["isError"], false);

        let dict = paths.load_dictionary();
        assert_eq!(dict.len(), 1);
        assert_eq!(dict[0].reading, "おーぷんひのぼいす");

        let bad = handle_json_rpc_line(
            &paths,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"add_dictionary_term","arguments":{"term":"   "}}}"#,
        )
        .unwrap();
        let vb: Value = serde_json::from_str(&bad).unwrap();
        assert_eq!(vb["result"]["isError"], true);

        let _ = std::fs::remove_dir_all(&root);
    }
}
