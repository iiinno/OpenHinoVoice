//! Cross-platform "Sign in with ChatGPT" (PKCE OAuth2 + OpenAI Responses API).
//!
//! Follows https://developers.openai.com/siwc/token-sharing-open-source:
//! opens the system browser for OAuth2 PKCE authorization, receives the callback
//! on `127.0.0.1:1455..1458/auth/callback`, exchanges the code for tokens, stores
//! them with `0600` permissions under the OpenHinoVoice config directory, and
//! supports model listing, token refresh, sign-out, and Fast-mode formatting.

use std::collections::HashMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const AUTHORIZE_URL: &str = "https://auth.openai.com/api/accounts/authorize";
const TOKEN_URL: &str = "https://auth.openai.com/api/accounts/oauth/token";
const DISCOVERY_URL: &str = "https://auth.openai.com/.well-known/openid-configuration";
const ISSUER: &str = "https://auth.openai.com";
const RESOURCE: &str = "https://api.openai.com/v1";
const API: &str = "https://api.openai.com/v1";
const SCOPE: &str = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct";
const PLAN_SCOPE: &str = "chatgpt.tokens.use.direct";
const CALLBACK_PATH: &str = "/auth/callback";
const PORTS: [u16; 4] = [1455, 1456, 1457, 1458];

static REFRESH_LOCK: Mutex<()> = Mutex::new(());

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Registration {
    host_id: String,
    client_id: String,
    email: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Tokens {
    access_token: String,
    refresh_token: String,
    id_token: String,
    expires_at: u64,
    scope: String,
}

#[derive(Debug, Clone, Default)]
pub struct AuthStatus {
    pub signed_in: bool,
    pub email: String,
    pub plan_usage: bool,
}

fn config_dir() -> PathBuf {
    let dir = dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("openhinovoice");
    let _ = fs::create_dir_all(&dir);
    dir
}

fn registration_path() -> PathBuf {
    config_dir().join("chatgpt.json")
}

fn tokens_path() -> PathBuf {
    config_dir().join("chatgpt_tokens.json")
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn build_agent(read_timeout_secs: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout_read(Duration::from_secs(read_timeout_secs))
        .timeout_write(Duration::from_secs(10))
        .build()
}

fn load_registration() -> Registration {
    fs::read_to_string(registration_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_registration(reg: &Registration) -> Result<(), String> {
    let body = serde_json::to_string_pretty(reg).map_err(|e| e.to_string())?;
    fs::write(registration_path(), body).map_err(|e| format!("登録情報を保存できません: {e}"))
}

fn load_tokens() -> Option<Tokens> {
    fs::read_to_string(tokens_path())
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
}

fn save_tokens(tokens: &Tokens) -> Result<(), String> {
    let body = serde_json::to_string_pretty(tokens).map_err(|e| e.to_string())?;
    let path = tokens_path();
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, body.as_bytes()).map_err(|e| format!("トークンを保存できません: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, &path).map_err(|e| format!("トークンを保存できません: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn has_plan_scope(scope: &str) -> bool {
    scope.split_whitespace().any(|s| s == PLAN_SCOPE)
}

pub fn status() -> AuthStatus {
    match load_tokens() {
        Some(t) => AuthStatus {
            signed_in: true,
            email: load_registration().email,
            plan_usage: has_plan_scope(&t.scope),
        },
        None => AuthStatus::default(),
    }
}

/// Starts the browser-based PKCE OAuth2 sign-in flow. Blocks until completion or timeout (5 min).
pub fn sign_in() -> Result<AuthStatus, String> {
    let mut reg = load_registration();
    if reg.host_id.is_empty() {
        reg.host_id = format!("urn:uuid:{}", uuid_v4()?);
        save_registration(&reg)?;
    }

    let (listener, port) = PORTS
        .iter()
        .find_map(|p| TcpListener::bind(("127.0.0.1", *p)).ok().map(|l| (l, *p)))
        .ok_or(
            "ローカルコールバック用ポート (1455〜1458) が使用中のためログインを開始できません",
        )?;

    let redirect_uri = format!("http://127.0.0.1:{port}{CALLBACK_PATH}");
    let verifier = base64url_encode(&random_bytes(32)?);
    let state = base64url_encode(&random_bytes(16)?);
    let nonce = base64url_encode(&random_bytes(16)?);
    let first = reg.client_id.is_empty();

    let mut params = vec![
        (
            "client_id",
            if first {
                "dynamic_agent_client".to_string()
            } else {
                reg.client_id.clone()
            },
        ),
        ("ext_agent_host_id", reg.host_id.clone()),
        ("response_type", "code".to_string()),
        ("redirect_uri", redirect_uri.clone()),
        ("scope", SCOPE.to_string()),
        ("resource", RESOURCE.to_string()),
        ("state", state.clone()),
        ("nonce", nonce.clone()),
        ("code_challenge_method", "S256".to_string()),
        ("code_challenge", pkce_challenge(&verifier)),
    ];
    if first {
        params.push(("agent_name_hint", "OpenHinoVoice".to_string()));
    } else if !reg.email.is_empty() {
        params.push(("login_hint", reg.email.clone()));
    }

    let url = format!("{AUTHORIZE_URL}?{}", encode_query(&params));
    open_browser(&url)?;

    let query = wait_for_callback(&listener, Duration::from_secs(300))?;
    if query.get("state").map(String::as_str) != Some(state.as_str()) {
        return Err(
            "ログイン応答の state が一致しませんでした。もう一度お試しください".to_string(),
        );
    }
    if let Some(err) = query.get("error") {
        return Err(if err == "access_denied" {
            "ログインがキャンセルされました".to_string()
        } else {
            format!("ログインに失敗しました: {err}")
        });
    }
    let code = query
        .get("code")
        .ok_or("認可コードを受け取れませんでした")?;

    match (first, query.get("client_id")) {
        (true, Some(id)) => reg.client_id = id.clone(),
        (true, None) => {
            return Err("クライアント登録が完了しませんでした。もう一度お試しください".to_string())
        }
        (false, Some(id)) if *id != reg.client_id => {
            return Err("登録済みの client_id と一致しませんでした".to_string())
        }
        _ => {}
    }

    let resp: TokenResponse = post_form(&[
        ("grant_type", "authorization_code"),
        ("client_id", &reg.client_id),
        ("code", code),
        ("code_verifier", &verifier),
        ("redirect_uri", &redirect_uri),
        ("resource", RESOURCE),
    ])?;

    let email = verify_id_token_claims(&resp.id_token, &reg.client_id, &nonce)?;
    reg.email = email;
    save_registration(&reg)?;

    let tokens = Tokens {
        access_token: resp.access_token,
        refresh_token: resp.refresh_token.unwrap_or_default(),
        id_token: resp.id_token,
        expires_at: now_secs() + resp.expires_in,
        scope: resp.scope.unwrap_or_default(),
    };
    let _guard = REFRESH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    save_tokens(&tokens)?;
    Ok(status())
}

pub fn sign_out() -> Result<(), String> {
    let _guard = REFRESH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(tokens) = load_tokens() {
        let reg = load_registration();
        let agent = build_agent(8);
        if let Ok(resp) = agent.get(DISCOVERY_URL).call() {
            if let Ok(text) = resp.into_string() {
                if let Ok(v) = serde_json::from_str::<Value>(&text) {
                    if let Some(revoke_url) = v["revocation_endpoint"].as_str() {
                        let _ = agent.post(revoke_url).send_form(&[
                            ("token", tokens.refresh_token.as_str()),
                            ("token_type_hint", "refresh_token"),
                            ("client_id", reg.client_id.as_str()),
                        ]);
                    }
                }
            }
        }
    }
    match fs::remove_file(tokens_path()) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("トークンを削除できませんでした: {e}")),
    }
}

fn access_token() -> Result<String, String> {
    let mut tokens = load_tokens().ok_or(
        "ChatGPT にログインしていません。「ブラウザで ChatGPT にログイン」からログインしてください",
    )?;
    if !has_plan_scope(&tokens.scope) {
        return Err(
            "ChatGPT プランの利用権限が許可されていません。再ログインしてください".to_string(),
        );
    }
    if tokens.expires_at > now_secs() + 60 {
        return Ok(tokens.access_token);
    }

    let _guard = REFRESH_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let latest = load_tokens().ok_or("ChatGPT からログアウトしています")?;
    if latest.expires_at > now_secs() + 60 {
        return Ok(latest.access_token);
    }
    tokens = latest;
    let reg = load_registration();
    let resp: TokenResponse = post_form(&[
        ("grant_type", "refresh_token"),
        ("client_id", &reg.client_id),
        ("refresh_token", &tokens.refresh_token),
        ("resource", RESOURCE),
    ])
    .map_err(|e| format!("{e}（ChatGPT に再ログインしてください）"))?;

    tokens.access_token = resp.access_token;
    if let Some(r) = resp.refresh_token {
        tokens.refresh_token = r;
    }
    tokens.expires_at = now_secs() + resp.expires_in;
    if let Some(s) = resp.scope {
        tokens.scope = s;
    }
    save_tokens(&tokens)?;
    Ok(tokens.access_token)
}

/// Fetches models available to the signed-in ChatGPT account as `(id, display_label)`.
pub fn list_models() -> Result<Vec<(String, String)>, String> {
    let token = access_token()?;
    let resp = build_agent(15)
        .get(&format!("{API}/models"))
        .set("Authorization", &format!("Bearer {token}"))
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(code, r) => {
                let body = r.into_string().unwrap_or_default();
                let snippet: String = body.chars().take(160).collect();
                format!("ChatGPT モデル一覧取得エラー HTTP {code}: {snippet}")
            }
            ureq::Error::Transport(t) => format!("ChatGPT モデル一覧への接続エラー: {t}"),
        })?;

    let text = resp.into_string().map_err(|e| e.to_string())?;
    let v: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;

    let mut models: Vec<(String, String)> = Vec::new();
    if let Some(arr) = v["models"].as_array() {
        for m in arr {
            if m["visibility"]
                .as_str()
                .map(|s| s == "list")
                .unwrap_or(true)
            {
                if let Some(slug) = m["slug"].as_str() {
                    let display = m["display_name"].as_str().unwrap_or(slug);
                    models.push((slug.to_string(), display.to_string()));
                }
            }
        }
    }
    if models.is_empty() {
        if let Some(arr) = v["data"].as_array() {
            for m in arr {
                if let Some(id) = m["id"].as_str() {
                    models.push((id.to_string(), id.to_string()));
                }
            }
        }
    }
    Ok(models)
}

/// Formats text via the ChatGPT Responses API (SSE streaming, supporting `fast` mode).
pub fn format_text(
    model: &str,
    instructions: &str,
    input: &str,
    fast: bool,
) -> Result<String, String> {
    let model = model.trim();
    if model.is_empty() {
        return Err("ChatGPT のモデル名が未選択です。モデル候補から選択してください".to_string());
    }
    let token = access_token()?;
    let mut body = json!({
        "model": model,
        "instructions": instructions,
        "input": [{ "role": "user", "content": input }],
        "store": false,
        "stream": true,
    });
    if fast {
        body["service_tier"] = json!("priority");
    }

    let body_str = serde_json::to_string(&body).map_err(|e| e.to_string())?;
    let resp = build_agent(30)
        .post(&format!("{API}/responses"))
        .set("Authorization", &format!("Bearer {token}"))
        .set("Content-Type", "application/json")
        .send_string(&body_str);

    let resp = match resp {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            let v: Value = serde_json::from_str(&text).unwrap_or_default();
            let err_code = v["error"]["code"].as_str().unwrap_or("");
            if fast && err_code == "subscription_sharing_unsupported_capability" {
                return format_text(model, instructions, input, false);
            }
            return Err(explain_chatgpt_error(code, err_code));
        }
        Err(ureq::Error::Transport(t)) => return Err(format!("ChatGPT への接続エラー: {t}")),
    };

    read_sse_response(resp.into_reader())
}

fn read_sse_response(reader: impl Read) -> Result<String, String> {
    let started = Instant::now();
    let mut out = String::new();
    for line in BufReader::new(reader).lines() {
        let line = line.map_err(|e| format!("ChatGPT ストリーム受信エラー: {e}"))?;
        if started.elapsed() > Duration::from_secs(30) {
            return Err("ChatGPT の応答がタイムアウトしました".to_string());
        }
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(event) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        match event["type"].as_str().unwrap_or("") {
            "response.output_text.delta" => {
                out.push_str(event["delta"].as_str().unwrap_or(""));
            }
            "response.completed" => return Ok(out.trim().to_string()),
            "response.failed" => {
                let code = event["response"]["error"]["code"].as_str().unwrap_or("");
                return Err(explain_chatgpt_error(0, code));
            }
            "response.incomplete" => {
                return Err("ChatGPT の応答が途中で終了しました".to_string());
            }
            _ => {}
        }
    }
    if !out.trim().is_empty() {
        Ok(out.trim().to_string())
    } else {
        Err("ChatGPT の応答が空でした".to_string())
    }
}

fn explain_chatgpt_error(http: u16, code: &str) -> String {
    match code {
        "subscription_sharing_usage_limit_exceeded" => {
            "ChatGPT プランの利用上限に達しました".to_string()
        }
        "subscription_sharing_user_not_eligible" => {
            "この ChatGPT プランでは利用できません（Plus / Pro が必要です）".to_string()
        }
        "subscription_sharing_usage_unavailable" | "subscription_sharing_user_unavailable" => {
            "ChatGPT が一時的に利用できません".to_string()
        }
        "subscription_sharing_invalid_user" => {
            "ChatGPT セッションが無効です。再ログインしてください".to_string()
        }
        "" => format!("ChatGPT API エラー (HTTP {http})"),
        other => format!("ChatGPT API エラー ({other})"),
    }
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    refresh_token: Option<String>,
    id_token: String,
    expires_in: u64,
    scope: Option<String>,
}

fn post_form<T: serde::de::DeserializeOwned>(form: &[(&str, &str)]) -> Result<T, String> {
    let resp = build_agent(15).post(TOKEN_URL).send_form(form);
    match resp {
        Ok(r) => {
            let text = r
                .into_string()
                .map_err(|e| format!("トークン応答の読み取り失敗: {e}"))?;
            serde_json::from_str(&text).map_err(|e| format!("トークン応答の解析失敗: {e}"))
        }
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            let v: Value = serde_json::from_str(&text).unwrap_or_default();
            Err(format!(
                "トークン取得に失敗しました (HTTP {code} {})",
                v["error"].as_str().unwrap_or("")
            ))
        }
        Err(e) => Err(format!("認証サーバーに接続できません: {e}")),
    }
}

fn verify_id_token_claims(id_token: &str, client_id: &str, nonce: &str) -> Result<String, String> {
    let payload_b64 = id_token
        .split('.')
        .nth(1)
        .ok_or("ID トークンの形式が不正です")?;
    let payload_bytes = base64url_decode(payload_b64)?;
    let claims: Value = serde_json::from_slice(&payload_bytes)
        .map_err(|_| "ID トークンのペイロード解析に失敗しました")?;

    let iss = claims["iss"].as_str().unwrap_or("");
    let exp = claims["exp"].as_u64().unwrap_or(0);
    let sub = claims["sub"].as_str().unwrap_or("");
    let claim_nonce = claims["nonce"].as_str().unwrap_or("");
    let aud_ok = match &claims["aud"] {
        Value::String(a) => a == client_id,
        Value::Array(arr) => arr.iter().any(|v| v.as_str() == Some(client_id)),
        _ => false,
    };

    if iss != ISSUER || !aud_ok || exp <= now_secs() || claim_nonce != nonce || sub.is_empty() {
        return Err("ID トークンの検証に失敗しました".to_string());
    }

    Ok(claims["email"].as_str().unwrap_or("").to_string())
}

fn wait_for_callback(
    listener: &TcpListener,
    timeout: Duration,
) -> Result<HashMap<String, String>, String> {
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let deadline = Instant::now() + timeout;
    loop {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false).ok();
                stream.set_read_timeout(Some(Duration::from_secs(5))).ok();
                let mut line = String::new();
                BufReader::new(&mut stream).read_line(&mut line).ok();
                let target = line.split_whitespace().nth(1).unwrap_or("");
                let (path, query) = target.split_once('?').unwrap_or((target, ""));
                if path != CALLBACK_PATH {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    continue;
                }
                let body = "<!doctype html><meta charset=utf-8><title>OpenHinoVoice</title><body style=\"font-family:sans-serif;padding:3em\"><h2>OpenHinoVoice にログインしました</h2><p>このブラウザタブは閉じてアプリへ戻れます。</p></body>";
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                return Ok(parse_query(query));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() > deadline {
                    return Err("ChatGPT ログインが 5 分以内に完了しませんでした".to_string());
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            Err(e) => return Err(format!("ログインコールバック受信エラー: {e}")),
        }
    }
}

fn open_browser(url: &str) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        Command::new("xdg-open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("ブラウザを開けませんでした (xdg-open): {e}"))?;
        Ok(())
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn()
            .map_err(|e| format!("ブラウザを開けませんでした: {e}"))?;
        Ok(())
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .spawn()
            .map_err(|e| format!("ブラウザを開けませんでした: {e}"))?;
        Ok(())
    }
}

fn pkce_challenge(verifier: &str) -> String {
    let hash = Sha256::digest(verifier.as_bytes());
    base64url_encode(&hash)
}

fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    #[cfg(unix)]
    {
        let mut f =
            fs::File::open("/dev/urandom").map_err(|e| format!("乱数生成に失敗しました: {e}"))?;
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf)
            .map_err(|e| format!("乱数生成に失敗しました: {e}"))?;
        Ok(buf)
    }
    #[cfg(not(unix))]
    {
        // Fallback entropy mix using SHA-256 over high-res timestamp + counter
        let mut out = Vec::with_capacity(n);
        let mut ctr: u64 = 0;
        while out.len() < n {
            let mut h = Sha256::new();
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            h.update(t.to_le_bytes());
            h.update(ctr.to_le_bytes());
            h.update(std::process::id().to_le_bytes());
            out.extend_from_slice(&h.finalize());
            ctr += 1;
        }
        out.truncate(n);
        Ok(out)
    }
}

fn uuid_v4() -> Result<String, String> {
    let mut b = random_bytes(16)?;
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h: String = b.iter().map(|x| format!("{x:02x}")).collect();
    Ok(format!(
        "{}-{}-{}-{}-{}",
        &h[0..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..32]
    ))
}

fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3f) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3f) as usize] as char);
        }
    }
    out
}

fn base64url_decode(input: &str) -> Result<Vec<u8>, String> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'-' | b'+' => Some(62),
            b'_' | b'/' => Some(63),
            _ => None,
        }
    }
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|&b| b != b'=')
        .map(|b| val(b).ok_or_else(|| "Base64 デコードに失敗しました".to_string()))
        .collect::<Result<_, _>>()?;
    let mut out = Vec::with_capacity((bytes.len() * 3) / 4);
    for chunk in bytes.chunks(4) {
        if chunk.len() < 2 {
            break;
        }
        out.push((chunk[0] << 2) | (chunk[1] >> 4));
        if chunk.len() > 2 {
            out.push((chunk[1] << 4) | (chunk[2] >> 2));
        }
        if chunk.len() > 3 {
            out.push((chunk[2] << 6) | chunk[3]);
        }
    }
    Ok(out)
}

fn percent_encode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

fn encode_query(params: &[(&str, String)]) -> String {
    params
        .iter()
        .map(|(k, v)| format!("{k}={}", percent_encode(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn parse_query(q: &str) -> HashMap<String, String> {
    q.split('&')
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (percent_decode(k), percent_decode(v)))
        .collect()
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                if let Ok(hex) = std::str::from_utf8(&b[i + 1..i + 3]) {
                    if let Ok(byte) = u8::from_str_radix(hex, 16) {
                        out.push(byte);
                        i += 3;
                        continue;
                    }
                }
                out.push(b'%');
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
