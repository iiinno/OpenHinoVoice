package dev.openhinovoice.data

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.util.Base64
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.ServerSocket
import java.net.SocketTimeoutException
import java.net.URL
import java.net.URLDecoder
import java.net.URLEncoder
import java.security.MessageDigest
import java.security.SecureRandom
import java.util.UUID
import java.util.concurrent.atomic.AtomicReference

data class ChatGptAuthStatus(
    val signedIn: Boolean = false,
    val email: String = "",
    val planUsage: Boolean = false,
)

/**
 * Android port of Desktop `chatgpt_auth.rs`: "Sign in with ChatGPT" (PKCE OAuth2 +
 * OpenAI Responses API SSE streaming + Fast-mode `service_tier: "priority"`).
 *
 * Follows https://developers.openai.com/siwc/token-sharing-open-source:
 * - Binds loopback callback on `127.0.0.1:1455..1458/auth/callback`
 * - Opens system browser for PKCE S256 authorization
 * - Verifies ID token claims (`iss`, `aud`, `exp`, `nonce`, `sub`)
 * - Stores registration & tokens in app-private `filesDir`
 * - Refreshes tokens automatically with a synchronized lock
 * - Lists models (`GET /v1/models`) and formats text via `POST /v1/responses` (SSE)
 */
object ChatGptAuthClient {

    private const val AUTHORIZE_URL = "https://auth.openai.com/api/accounts/authorize"
    private const val TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
    private const val DISCOVERY_URL = "https://auth.openai.com/.well-known/openid-configuration"
    private const val ISSUER = "https://auth.openai.com"
    private const val RESOURCE = "https://api.openai.com/v1"
    private const val API = "https://api.openai.com/v1"
    private const val SCOPE =
        "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
    private const val PLAN_SCOPE = "chatgpt.tokens.use.direct"
    private const val CALLBACK_PATH = "/auth/callback"
    private val PORTS = intArrayOf(1455, 1456, 1457, 1458)

    const val USAGE_URL = "https://chatgpt.com/settings/usage"
    const val DEFAULT_MODEL = "gpt-5.4-mini"

    private const val REG_FILE = "chatgpt.json"
    private const val TOKENS_FILE = "chatgpt_tokens.json"

    private val appContextRef = AtomicReference<Context?>(null)
    private val activeServerSocket = AtomicReference<ServerSocket?>(null)
    private val refreshLock = Any()

    fun init(context: Context) {
        appContextRef.compareAndSet(null, context.applicationContext)
    }

    private fun requireContext(context: Context? = null): Context {
        if (context != null) {
            init(context)
            return context.applicationContext
        }
        return appContextRef.get()
            ?: throw IllegalStateException("ChatGptAuthClient が初期化されていません")
    }

    private data class Registration(
        val hostId: String = "",
        val clientId: String = "",
        val email: String = "",
    )

    private data class Tokens(
        val accessToken: String,
        val refreshToken: String,
        val idToken: String,
        val expiresAt: Long,
        val scope: String,
    )

    private fun nowSecs(): Long = System.currentTimeMillis() / 1000L

    private fun regFile(ctx: Context): File = File(ctx.filesDir, REG_FILE)
    private fun tokensFile(ctx: Context): File = File(ctx.filesDir, TOKENS_FILE)

    private fun loadRegistration(ctx: Context): Registration {
        val f = regFile(ctx)
        if (!f.exists()) return Registration()
        return runCatching {
            val obj = JSONObject(f.readText(Charsets.UTF_8))
            Registration(
                hostId = obj.optString("host_id", ""),
                clientId = obj.optString("client_id", ""),
                email = obj.optString("email", ""),
            )
        }.getOrDefault(Registration())
    }

    private fun saveRegistration(ctx: Context, reg: Registration) {
        val obj = JSONObject()
            .put("host_id", reg.hostId)
            .put("client_id", reg.clientId)
            .put("email", reg.email)
        atomicWrite(regFile(ctx), obj.toString(2))
    }

    private fun loadTokens(ctx: Context): Tokens? {
        val f = tokensFile(ctx)
        if (!f.exists()) return null
        return runCatching {
            val obj = JSONObject(f.readText(Charsets.UTF_8))
            val access = obj.optString("access_token", "")
            if (access.isEmpty()) return null
            Tokens(
                accessToken = access,
                refreshToken = obj.optString("refresh_token", ""),
                idToken = obj.optString("id_token", ""),
                expiresAt = obj.optLong("expires_at", 0L),
                scope = obj.optString("scope", ""),
            )
        }.getOrNull()
    }

    private fun saveTokens(ctx: Context, tokens: Tokens) {
        val obj = JSONObject()
            .put("access_token", tokens.accessToken)
            .put("refresh_token", tokens.refreshToken)
            .put("id_token", tokens.idToken)
            .put("expires_at", tokens.expiresAt)
            .put("scope", tokens.scope)
        atomicWrite(tokensFile(ctx), obj.toString(2))
    }

    private fun atomicWrite(target: File, text: String) {
        val tmp = File(target.parentFile, "${target.name}.tmp")
        tmp.writeText(text, Charsets.UTF_8)
        tmp.setReadable(false, false)
        tmp.setReadable(true, true)
        tmp.setWritable(false, false)
        tmp.setWritable(true, true)
        if (!tmp.renameTo(target)) {
            target.writeText(text, Charsets.UTF_8)
            tmp.delete()
        }
        target.setReadable(false, false)
        target.setReadable(true, true)
        target.setWritable(false, false)
        target.setWritable(true, true)
    }

    private fun hasPlanScope(scope: String): Boolean =
        scope.split(Regex("\\s+")).any { it == PLAN_SCOPE }

    fun status(context: Context? = null): ChatGptAuthStatus {
        val ctx = runCatching { requireContext(context) }.getOrNull() ?: return ChatGptAuthStatus()
        val tokens = loadTokens(ctx) ?: return ChatGptAuthStatus()
        val reg = loadRegistration(ctx)
        return ChatGptAuthStatus(
            signedIn = true,
            email = reg.email,
            planUsage = hasPlanScope(tokens.scope),
        )
    }

    fun isSignedIn(context: Context? = null): Boolean = status(context).signedIn

    fun cancelSignIn() {
        runCatching { activeServerSocket.getAndSet(null)?.close() }
    }

    fun openUsagePage(context: Context) {
        val intent = Intent(Intent.ACTION_VIEW, Uri.parse(USAGE_URL)).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        runCatching { context.startActivity(intent) }
    }

    /**
     * Launches the system browser for PKCE OAuth2 login and waits up to 5 minutes
     * for the loopback callback on `127.0.0.1:1455..1458/auth/callback`.
     */
    suspend fun signIn(context: Context): Result<ChatGptAuthStatus> = withContext(Dispatchers.IO) {
        runCatching {
            val ctx = requireContext(context)
            var reg = loadRegistration(ctx)
            if (reg.hostId.isEmpty()) {
                reg = reg.copy(hostId = "urn:uuid:${UUID.randomUUID()}")
                saveRegistration(ctx, reg)
            }

            // Close any previous pending callback listener
            cancelSignIn()

            val (server, port) = bindCallbackSocket()
            activeServerSocket.set(server)

            try {
                val redirectUri = "http://127.0.0.1:$port$CALLBACK_PATH"
                val verifier = base64UrlEncode(randomBytes(32))
                val state = base64UrlEncode(randomBytes(16))
                val nonce = base64UrlEncode(randomBytes(16))
                val first = reg.clientId.isEmpty()

                val params = mutableListOf(
                    "client_id" to if (first) "dynamic_agent_client" else reg.clientId,
                    "ext_agent_host_id" to reg.hostId,
                    "response_type" to "code",
                    "redirect_uri" to redirectUri,
                    "scope" to SCOPE,
                    "resource" to RESOURCE,
                    "state" to state,
                    "nonce" to nonce,
                    "code_challenge_method" to "S256",
                    "code_challenge" to pkceChallenge(verifier),
                )
                if (first) {
                    params.add("agent_name_hint" to "OpenHinoVoice")
                } else if (reg.email.isNotEmpty()) {
                    params.add("login_hint" to reg.email)
                }

                val authUrl = "$AUTHORIZE_URL?${encodeForm(params)}"
                val browserIntent = Intent(Intent.ACTION_VIEW, Uri.parse(authUrl)).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                try {
                    ctx.startActivity(browserIntent)
                } catch (e: Exception) {
                    throw IllegalStateException("ブラウザを開けませんでした: ${e.message}")
                }

                val query = waitForCallback(server, timeoutMs = 300_000L)
                if (query["state"] != state) {
                    throw IllegalStateException("ログイン応答の state が一致しませんでした。もう一度お試しください")
                }
                val err = query["error"]
                if (!err.isNullOrEmpty()) {
                    if (err == "access_denied") {
                        throw IllegalStateException("ログインがキャンセルされました")
                    }
                    throw IllegalStateException("ログインに失敗しました: $err")
                }
                val code = query["code"]?.takeIf { it.isNotEmpty() }
                    ?: throw IllegalStateException("認可コードを受け取れませんでした")

                val returnedClientId = query["client_id"]
                when {
                    first && !returnedClientId.isNullOrEmpty() -> {
                        reg = reg.copy(clientId = returnedClientId)
                    }
                    first -> {
                        throw IllegalStateException("クライアント登録が完了しませんでした。もう一度お試しください")
                    }
                    !returnedClientId.isNullOrEmpty() && returnedClientId != reg.clientId -> {
                        throw IllegalStateException("登録済みの client_id と一致しませんでした")
                    }
                }

                val tokenResp = postTokenForm(
                    listOf(
                        "grant_type" to "authorization_code",
                        "client_id" to reg.clientId,
                        "code" to code,
                        "code_verifier" to verifier,
                        "redirect_uri" to redirectUri,
                        "resource" to RESOURCE,
                    ),
                )

                val email = verifyIdTokenClaims(
                    idToken = tokenResp.idToken,
                    clientId = reg.clientId,
                    nonce = nonce,
                )
                reg = reg.copy(email = email)
                saveRegistration(ctx, reg)

                val tokens = Tokens(
                    accessToken = tokenResp.accessToken,
                    refreshToken = tokenResp.refreshToken,
                    idToken = tokenResp.idToken,
                    expiresAt = nowSecs() + tokenResp.expiresIn,
                    scope = tokenResp.scope,
                )
                synchronized(refreshLock) {
                    saveTokens(ctx, tokens)
                }
                status(ctx)
            } finally {
                activeServerSocket.compareAndSet(server, null)
                runCatching { server.close() }
            }
        }
    }

    suspend fun signOut(context: Context): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val ctx = requireContext(context)
            synchronized(refreshLock) {
                val tokens = loadTokens(ctx)
                if (tokens != null && tokens.refreshToken.isNotEmpty()) {
                    val reg = loadRegistration(ctx)
                    runCatching {
                        val discovery = httpGet(DISCOVERY_URL, emptyMap(), readTimeoutMs = 8_000)
                        val revokeUrl = JSONObject(discovery).optString("revocation_endpoint", "")
                        if (revokeUrl.isNotEmpty()) {
                            httpPostForm(
                                urlString = revokeUrl,
                                form = listOf(
                                    "token" to tokens.refreshToken,
                                    "token_type_hint" to "refresh_token",
                                    "client_id" to reg.clientId,
                                ),
                                readTimeoutMs = 8_000,
                            )
                        }
                    }
                }
                val f = tokensFile(ctx)
                if (f.exists()) {
                    f.delete()
                }
            }
        }
    }

    fun getValidAccessToken(context: Context? = null): String {
        val ctx = requireContext(context)
        val initial = loadTokens(ctx)
            ?: throw IllegalStateException("ChatGPT にログインしていません。「ブラウザで ChatGPT にログイン」からログインしてください")
        if (!hasPlanScope(initial.scope)) {
            throw IllegalStateException("ChatGPT プランの利用権限が許可されていません。再ログインしてください")
        }
        if (initial.expiresAt > nowSecs() + 60L) {
            return initial.accessToken
        }

        synchronized(refreshLock) {
            val latest = loadTokens(ctx)
                ?: throw IllegalStateException("ChatGPT からログアウトしています")
            if (latest.expiresAt > nowSecs() + 60L) {
                return latest.accessToken
            }
            val reg = loadRegistration(ctx)
            val refreshed = try {
                postTokenForm(
                    listOf(
                        "grant_type" to "refresh_token",
                        "client_id" to reg.clientId,
                        "refresh_token" to latest.refreshToken,
                        "resource" to RESOURCE,
                    ),
                )
            } catch (e: Exception) {
                throw IllegalStateException("${e.message}（ChatGPT に再ログインしてください）")
            }

            val updated = Tokens(
                accessToken = refreshed.accessToken,
                refreshToken = refreshed.refreshToken.ifEmpty { latest.refreshToken },
                idToken = refreshed.idToken.ifEmpty { latest.idToken },
                expiresAt = nowSecs() + refreshed.expiresIn,
                scope = refreshed.scope.ifEmpty { latest.scope },
            )
            saveTokens(ctx, updated)
            return updated.accessToken
        }
    }

    /**
     * Fetches models available to the signed-in ChatGPT account (`GET /v1/models`).
     */
    fun listModels(context: Context? = null): List<AiModelOption> {
        val token = getValidAccessToken(context)
        val body = httpGet(
            urlString = "$API/models",
            headers = mapOf(
                "Authorization" to "Bearer $token",
                "Accept" to "application/json",
            ),
            readTimeoutMs = 15_000,
        )
        val json = JSONObject(body)
        val out = mutableListOf<AiModelOption>()
        val modelsArr = json.optJSONArray("models")
        if (modelsArr != null) {
            for (i in 0 until modelsArr.length()) {
                val m = modelsArr.optJSONObject(i) ?: continue
                val visibility = m.optString("visibility", "list")
                if (visibility != "list") continue
                val slug = m.optString("slug", "").trim()
                if (slug.isEmpty()) continue
                val display = m.optString("display_name", "").trim().ifEmpty { slug }
                out.add(AiModelOption(id = slug, label = display))
            }
        }
        if (out.isEmpty()) {
            val dataArr = json.optJSONArray("data")
            if (dataArr != null) {
                for (i in 0 until dataArr.length()) {
                    val m = dataArr.optJSONObject(i) ?: continue
                    val id = m.optString("id", "").trim()
                    if (id.isNotEmpty()) {
                        out.add(AiModelOption(id = id, label = id))
                    }
                }
            }
        }
        return out.distinctBy { it.id }
    }

    /**
     * Formats text via OpenAI Responses API (SSE streaming), supporting Fast mode
     * (`service_tier: "priority"`) with automatic fallback if unsupported by the plan.
     */
    fun formatText(
        model: String,
        instructions: String,
        input: String,
        fast: Boolean,
        context: Context? = null,
    ): String {
        val trimmedModel = model.trim().ifEmpty { DEFAULT_MODEL }
        val token = getValidAccessToken(context)
        val payload = JSONObject()
            .put("model", trimmedModel)
            .put("instructions", instructions)
            .put(
                "input",
                JSONArray().put(
                    JSONObject()
                        .put("role", "user")
                        .put("content", input),
                ),
            )
            .put("store", false)
            .put("stream", true)
        if (fast) {
            payload.put("service_tier", "priority")
        }

        val conn = (URL("$API/responses").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 10_000
            readTimeout = 30_000
            doInput = true
            doOutput = true
            setRequestProperty("Authorization", "Bearer $token")
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
        }

        try {
            conn.outputStream.use { os ->
                os.write(payload.toString().toByteArray(Charsets.UTF_8))
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                val errBody = conn.errorStream?.let { s ->
                    BufferedReader(InputStreamReader(s, Charsets.UTF_8)).use { it.readText() }
                }.orEmpty()
                val errCode = runCatching {
                    JSONObject(errBody).optJSONObject("error")?.optString("code", "").orEmpty()
                }.getOrDefault("")
                if (fast && errCode == "subscription_sharing_unsupported_capability") {
                    conn.disconnect()
                    return formatText(trimmedModel, instructions, input, fast = false, context = context)
                }
                throw IllegalStateException(explainChatGptError(code, errCode))
            }

            return readSseResponse(conn.inputStream)
        } finally {
            conn.disconnect()
        }
    }

    private fun readSseResponse(inputStream: java.io.InputStream): String {
        val startedMs = System.currentTimeMillis()
        val out = StringBuilder()
        BufferedReader(InputStreamReader(inputStream, Charsets.UTF_8)).use { reader ->
            while (true) {
                val line = reader.readLine() ?: break
                if (System.currentTimeMillis() - startedMs > 30_000L) {
                    throw IllegalStateException("ChatGPT の応答がタイムアウトしました")
                }
                if (!line.startsWith("data:")) continue
                val data = line.removePrefix("data:").trim()
                if (data.isEmpty() || data == "[DONE]") continue
                val event = runCatching { JSONObject(data) }.getOrNull() ?: continue
                when (event.optString("type", "")) {
                    "response.output_text.delta" -> {
                        out.append(event.optString("delta", ""))
                    }
                    "response.completed" -> {
                        return out.toString().trim()
                    }
                    "response.failed" -> {
                        val errCode = event.optJSONObject("response")
                            ?.optJSONObject("error")
                            ?.optString("code", "")
                            .orEmpty()
                        throw IllegalStateException(explainChatGptError(0, errCode))
                    }
                    "response.incomplete" -> {
                        throw IllegalStateException("ChatGPT の応答が途中で終了しました")
                    }
                }
            }
        }
        val text = out.toString().trim()
        if (text.isNotEmpty()) return text
        throw IllegalStateException("ChatGPT の応答が空でした")
    }

    private fun explainChatGptError(http: Int, code: String): String = when (code) {
        "subscription_sharing_usage_limit_exceeded" ->
            "ChatGPT プランの利用上限に達しました"
        "subscription_sharing_user_not_eligible" ->
            "この ChatGPT プランでは利用できません（Plus / Pro が必要です）"
        "subscription_sharing_usage_unavailable",
        "subscription_sharing_user_unavailable",
        -> "ChatGPT が一時的に利用できません"
        "subscription_sharing_invalid_user" ->
            "ChatGPT セッションが無効です。再ログインしてください"
        "" -> "ChatGPT API エラー (HTTP $http)"
        else -> "ChatGPT API エラー ($code)"
    }

    private fun bindCallbackSocket(): Pair<ServerSocket, Int> {
        val loopback = InetAddress.getByName("127.0.0.1")
        for (port in PORTS) {
            try {
                val server = ServerSocket().apply {
                    reuseAddress = true
                    bind(java.net.InetSocketAddress(loopback, port), 4)
                    soTimeout = 500
                }
                return server to port
            } catch (_: Exception) {
                // Try next port
            }
        }
        throw IllegalStateException(
            "ローカルコールバック用ポート (1455〜1458) が使用中のためログインを開始できません",
        )
    }

    private fun waitForCallback(server: ServerSocket, timeoutMs: Long): Map<String, String> {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (System.currentTimeMillis() < deadline) {
            val socket = try {
                server.accept()
            } catch (_: SocketTimeoutException) {
                continue
            } catch (e: Exception) {
                if (server.isClosed) {
                    throw IllegalStateException("ログインがキャンセルされました")
                }
                throw IllegalStateException("ログインコールバック受信エラー: ${e.message}")
            }

            socket.use { s ->
                s.soTimeout = 5_000
                val reader = BufferedReader(InputStreamReader(s.getInputStream(), Charsets.UTF_8))
                val requestLine = reader.readLine().orEmpty()
                val target = requestLine.split(' ').getOrNull(1).orEmpty()
                val qIdx = target.indexOf('?')
                val path = if (qIdx >= 0) target.substring(0, qIdx) else target
                val queryStr = if (qIdx >= 0) target.substring(qIdx + 1) else ""

                if (path != CALLBACK_PATH) {
                    val notFound = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    s.getOutputStream().write(notFound.toByteArray(Charsets.UTF_8))
                    s.getOutputStream().flush()
                    return@use
                }

                val html = "<!doctype html><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\">" +
                    "<title>OpenHinoVoice</title>" +
                    "<body style=\"font-family:sans-serif;padding:2.5em;background:#FAF6F2;color:#1F1A17\">" +
                    "<h2>OpenHinoVoice にログインしました</h2>" +
                    "<p>このブラウザタブを閉じて、OpenHinoVoice アプリへ戻ってください。</p></body>"
                val htmlBytes = html.toByteArray(Charsets.UTF_8)
                val response = "HTTP/1.1 200 OK\r\n" +
                    "Content-Type: text/html; charset=utf-8\r\n" +
                    "Content-Length: ${htmlBytes.size}\r\n" +
                    "Connection: close\r\n\r\n"
                val out = s.getOutputStream()
                out.write(response.toByteArray(Charsets.UTF_8))
                out.write(htmlBytes)
                out.flush()
                return parseQuery(queryStr)
            }
        }
        throw IllegalStateException("ChatGPT ログインが 5 分以内に完了しませんでした")
    }

    private data class TokenResponse(
        val accessToken: String,
        val refreshToken: String,
        val idToken: String,
        val expiresIn: Long,
        val scope: String,
    )

    private fun postTokenForm(form: List<Pair<String, String>>): TokenResponse {
        val text = httpPostForm(TOKEN_URL, form, readTimeoutMs = 15_000)
        val obj = JSONObject(text)
        val access = obj.optString("access_token", "")
        if (access.isEmpty()) {
            throw IllegalStateException("トークン応答に access_token が含まれていません")
        }
        return TokenResponse(
            accessToken = access,
            refreshToken = obj.optString("refresh_token", ""),
            idToken = obj.optString("id_token", ""),
            expiresIn = obj.optLong("expires_in", 3600L),
            scope = obj.optString("scope", ""),
        )
    }

    private fun verifyIdTokenClaims(idToken: String, clientId: String, nonce: String): String {
        val parts = idToken.split('.')
        if (parts.size < 2) throw IllegalStateException("ID トークンの形式が不正です")
        val payloadBytes = Base64.decode(parts[1], Base64.URL_SAFE or Base64.NO_PADDING or Base64.NO_WRAP)
        val claims = JSONObject(String(payloadBytes, Charsets.UTF_8))

        val iss = claims.optString("iss", "")
        val exp = claims.optLong("exp", 0L)
        val sub = claims.optString("sub", "")
        val claimNonce = claims.optString("nonce", "")
        val audVal = claims.opt("aud")
        val audOk = when (audVal) {
            is String -> audVal == clientId
            is JSONArray -> (0 until audVal.length()).any { audVal.optString(it) == clientId }
            else -> false
        }

        if (iss != ISSUER || !audOk || exp <= nowSecs() || claimNonce != nonce || sub.isEmpty()) {
            throw IllegalStateException("ID トークンの検証に失敗しました")
        }
        return claims.optString("email", "")
    }

    private fun httpGet(
        urlString: String,
        headers: Map<String, String>,
        readTimeoutMs: Int,
    ): String {
        val conn = (URL(urlString).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 10_000
            readTimeout = readTimeoutMs
            doInput = true
            headers.forEach { (k, v) -> setRequestProperty(k, v) }
        }
        return try {
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.let { s ->
                BufferedReader(InputStreamReader(s, Charsets.UTF_8)).use { it.readText() }
            }.orEmpty()
            if (code !in 200..299) {
                throw IllegalStateException("ChatGPT API エラー HTTP $code: ${text.take(160)}")
            }
            text
        } finally {
            conn.disconnect()
        }
    }

    private fun httpPostForm(
        urlString: String,
        form: List<Pair<String, String>>,
        readTimeoutMs: Int,
    ): String {
        val body = encodeForm(form)
        val conn = (URL(urlString).openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 10_000
            readTimeout = readTimeoutMs
            doInput = true
            doOutput = true
            setRequestProperty("Content-Type", "application/x-www-form-urlencoded")
            setRequestProperty("Accept", "application/json")
        }
        return try {
            conn.outputStream.use { os ->
                os.write(body.toByteArray(Charsets.UTF_8))
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.let { s ->
                BufferedReader(InputStreamReader(s, Charsets.UTF_8)).use { it.readText() }
            }.orEmpty()
            if (code !in 200..299) {
                val errCode = runCatching { JSONObject(text).optString("error", "") }.getOrDefault("")
                throw IllegalStateException("トークン取得に失敗しました (HTTP $code $errCode)".trim())
            }
            text
        } finally {
            conn.disconnect()
        }
    }

    private fun randomBytes(n: Int): ByteArray = ByteArray(n).also { SecureRandom().nextBytes(it) }

    private fun base64UrlEncode(bytes: ByteArray): String =
        Base64.encodeToString(bytes, Base64.URL_SAFE or Base64.NO_PADDING or Base64.NO_WRAP)

    private fun pkceChallenge(verifier: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(verifier.toByteArray(Charsets.US_ASCII))
        return base64UrlEncode(digest)
    }

    private fun encodeForm(params: List<Pair<String, String>>): String =
        params.joinToString("&") { (k, v) ->
            "${URLEncoder.encode(k, "UTF-8")}=${URLEncoder.encode(v, "UTF-8").replace("+", "%20")}"
        }

    private fun parseQuery(query: String): Map<String, String> {
        if (query.isEmpty()) return emptyMap()
        return query.split('&').mapNotNull { kv ->
            val idx = kv.indexOf('=')
            if (idx <= 0) return@mapNotNull null
            val k = URLDecoder.decode(kv.substring(0, idx), "UTF-8")
            val v = URLDecoder.decode(kv.substring(idx + 1), "UTF-8")
            k to v
        }.toMap()
    }
}
