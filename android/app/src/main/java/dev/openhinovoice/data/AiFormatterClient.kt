package dev.openhinovoice.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL

data class AiFormatResult(
    val text: String,
    val usedAi: Boolean,
    val elapsedMs: Long,
    val warning: String? = null,
)

data class AiModelOption(
    val id: String,
    val label: String,
)

data class AiConnectionTestResult(
    val ok: Boolean,
    val message: String,
    val elapsedMs: Long,
)

/**
 * Desktop-parity AI transcript post-processing client supporting OpenAI-compatible APIs
 * (including local Ollama / llama-server / vLLM / OpenAI / Gemini OpenAI-compat) and
 * Anthropic-compatible APIs, with live `/models` discovery and safe fallback to Tier-0.
 */
object AiFormatterClient {

    const val DEFAULT_SYSTEM_PROMPT =
        "あなたは日本語音声認識の後処理エンジンです。" +
            "入力された話し言葉のテキストに適切な句読点を補い、" +
            "「えー」「あのー」「えっと」などの不要なフィラーを取り除き、" +
            "明らかな同音異義語の誤変換だけを自然な日本語に整えてください。" +
            "意味を変えたり、説明や前置きを付け加えたりせず、整形後のテキストのみを出力してください。"

    const val DEFAULT_EDIT_SYSTEM_PROMPT =
        "あなたは日本語テキスト編集エンジンです。" +
            "ユーザーから与えられた「選択テキスト」を「音声指示」に従って自然に書き換えてください。" +
            "説明や前置き、引用符は一切付けず、書き換え後のテキストのみを出力してください。"

    private const val CONNECT_TIMEOUT_MS = 5_000
    private const val READ_TIMEOUT_MS = 15_000

    suspend fun formatIfEnabled(
        settings: OhvSettings,
        input: String,
        selectedText: String? = null,
    ): AiFormatResult {
        val trimmed = input.trim()
        if (trimmed.isEmpty() || settings.aiProvider == "local-tier0") {
            return AiFormatResult(text = input, usedAi = false, elapsedMs = 0L)
        }

        val isVoiceEdit = settings.editMode && !selectedText.isNullOrBlank()
        val systemPrompt = if (isVoiceEdit) DEFAULT_EDIT_SYSTEM_PROMPT else effectivePrompt(settings)
        val userContent = if (isVoiceEdit) {
            "【選択テキスト】\n${selectedText!!.trim()}\n\n【音声指示】\n$trimmed"
        } else {
            trimmed
        }

        return withContext(Dispatchers.IO) {
            val startNs = System.nanoTime()
            val result = runCatching {
                when (settings.aiProvider) {
                    "chatgpt" -> ChatGptAuthClient.formatText(
                        model = settings.aiChatGptModel.ifBlank { ChatGptAuthClient.DEFAULT_MODEL },
                        instructions = systemPrompt,
                        input = userContent,
                        fast = settings.aiFast,
                    )
                    "openai-compat" -> callOpenAiCompat(settings, userContent, systemPrompt)
                    "anthropic" -> callAnthropic(settings, userContent, systemPrompt)
                    else -> trimmed
                }
            }
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L
            result.fold(
                onSuccess = { formatted ->
                    AiFormatResult(
                        text = formatted.ifBlank { input },
                        usedAi = formatted.isNotBlank(),
                        elapsedMs = elapsedMs,
                    )
                },
                onFailure = { err ->
                    AiFormatResult(
                        text = input,
                        usedAi = false,
                        elapsedMs = elapsedMs,
                        warning = err.message ?: "AI 整形に失敗したためルール整形結果を使用しました",
                    )
                },
            )
        }
    }

    suspend fun testConnection(settings: OhvSettings): AiConnectionTestResult {
        return withContext(Dispatchers.IO) {
            val startNs = System.nanoTime()
            val sample = "えーと今日はいい天気ですね"
            val result = runCatching {
                when (settings.aiProvider) {
                    "chatgpt" -> ChatGptAuthClient.formatText(
                        model = settings.aiChatGptModel.ifBlank { ChatGptAuthClient.DEFAULT_MODEL },
                        instructions = effectivePrompt(settings),
                        input = sample,
                        fast = settings.aiFast,
                    )
                    "openai-compat" -> callOpenAiCompat(settings, sample)
                    "anthropic" -> callAnthropic(settings, sample)
                    else -> "ルール整形モード（オフライン・接続不要）"
                }
            }
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L
            result.fold(
                onSuccess = { out ->
                    AiConnectionTestResult(
                        ok = true,
                        message = "接続成功（${elapsedMs}ms）: $out",
                        elapsedMs = elapsedMs,
                    )
                },
                onFailure = { err ->
                    AiConnectionTestResult(
                        ok = false,
                        message = err.message ?: "接続テストに失敗しました",
                        elapsedMs = elapsedMs,
                    )
                },
            )
        }
    }

    suspend fun fetchModels(settings: OhvSettings): Result<List<AiModelOption>> {
        return withContext(Dispatchers.IO) {
            runCatching {
                when (settings.aiProvider) {
                    "chatgpt" -> ChatGptAuthClient.listModels()
                    "openai-compat" -> fetchOpenAiModels(settings)
                    "anthropic" -> fetchAnthropicModels(settings)
                    else -> emptyList()
                }
            }
        }
    }

    private fun effectivePrompt(settings: OhvSettings): String =
        settings.aiCustomPrompt.trim().ifEmpty { DEFAULT_SYSTEM_PROMPT }

    private fun callOpenAiCompat(
        settings: OhvSettings,
        input: String,
        systemPrompt: String = effectivePrompt(settings),
    ): String {
        val base = settings.aiBaseUrl.trim().trimEnd('/')
        require(base.isNotEmpty()) { "Base URL が未設定です" }
        val model = settings.aiModel.trim()
        require(model.isNotEmpty()) { "モデル名が未設定です" }

        val url = if (base.endsWith("/chat/completions")) base else "$base/chat/completions"
        val payload = JSONObject()
            .put("model", model)
            .put("temperature", 0.1)
            .put(
                "messages",
                JSONArray()
                    .put(JSONObject().put("role", "system").put("content", systemPrompt))
                    .put(JSONObject().put("role", "user").put("content", input)),
            )
        if (settings.aiFast && base.contains("api.openai.com")) {
            payload.put("service_tier", "priority")
        }

        val headers = buildMap {
            put("Content-Type", "application/json")
            put("Accept", "application/json")
            val key = settings.aiApiKey.trim()
            if (key.isNotEmpty()) {
                put("Authorization", "Bearer $key")
            }
        }

        val respBody = httpRequest("POST", url, headers, payload.toString())
        val json = JSONObject(respBody)
        val content = json.optJSONArray("choices")
            ?.optJSONObject(0)
            ?.optJSONObject("message")
            ?.optString("content", "")
            ?.trim()
            .orEmpty()
        require(content.isNotEmpty()) { "API レスポンスに整形結果が含まれていませんでした" }
        return content
    }

    private fun callAnthropic(
        settings: OhvSettings,
        input: String,
        systemPrompt: String = effectivePrompt(settings),
    ): String {
        val base = settings.aiBaseUrl.trim().trimEnd('/').ifEmpty { "https://api.anthropic.com/v1" }
        val model = settings.aiModel.trim()
        require(model.isNotEmpty()) { "モデル名が未設定です" }
        val apiKey = settings.aiApiKey.trim()
        require(apiKey.isNotEmpty()) { "API キーが未設定です" }

        val url = if (base.endsWith("/messages")) base else "$base/messages"
        val payload = JSONObject()
            .put("model", model)
            .put("max_tokens", 1024)
            .put("temperature", 0.1)
            .put("system", systemPrompt)
            .put(
                "messages",
                JSONArray().put(JSONObject().put("role", "user").put("content", input)),
            )

        val headers = mapOf(
            "Content-Type" to "application/json",
            "Accept" to "application/json",
            "x-api-key" to apiKey,
            "anthropic-version" to "2023-06-01",
        )

        val respBody = httpRequest("POST", url, headers, payload.toString())
        val json = JSONObject(respBody)
        val content = json.optJSONArray("content")
            ?.optJSONObject(0)
            ?.optString("text", "")
            ?.trim()
            .orEmpty()
        require(content.isNotEmpty()) { "Anthropic レスポンスに整形結果が含まれていませんでした" }
        return content
    }

    private fun fetchOpenAiModels(settings: OhvSettings): List<AiModelOption> {
        val base = settings.aiBaseUrl.trim().trimEnd('/')
        require(base.isNotEmpty()) { "Base URL を入力してください" }
        val root = base.removeSuffix("/chat/completions")
        val url = if (root.endsWith("/models")) root else "$root/models"
        val headers = buildMap {
            put("Accept", "application/json")
            val key = settings.aiApiKey.trim()
            if (key.isNotEmpty()) {
                put("Authorization", "Bearer $key")
            }
        }
        val body = httpRequest("GET", url, headers, null)
        return parseModelsJson(body)
    }

    private fun fetchAnthropicModels(settings: OhvSettings): List<AiModelOption> {
        val base = settings.aiBaseUrl.trim().trimEnd('/').ifEmpty { "https://api.anthropic.com/v1" }
        val apiKey = settings.aiApiKey.trim()
        require(apiKey.isNotEmpty()) { "API キーを入力してください" }
        val root = base.removeSuffix("/messages")
        val url = if (root.endsWith("/models")) root else "$root/models"
        val headers = mapOf(
            "Accept" to "application/json",
            "x-api-key" to apiKey,
            "anthropic-version" to "2023-06-01",
        )
        val body = httpRequest("GET", url, headers, null)
        return parseModelsJson(body)
    }

    private fun parseModelsJson(body: String): List<AiModelOption> {
        val json = JSONObject(body)
        val data = json.optJSONArray("data") ?: json.optJSONArray("models") ?: return emptyList()
        return buildList(data.length()) {
            for (i in 0 until data.length()) {
                val obj = data.optJSONObject(i) ?: continue
                val id = obj.optString("id", "").trim()
                    .ifEmpty { obj.optString("name", "").trim().removePrefix("models/") }
                if (id.isEmpty()) continue
                val displayName = obj.optString("display_name", "").trim()
                    .ifEmpty { obj.optString("displayName", "").trim() }
                    .ifEmpty { id }
                add(AiModelOption(id = id, label = displayName))
            }
        }.distinctBy { it.id }.sortedBy { it.id }
    }

    private fun httpRequest(
        method: String,
        urlString: String,
        headers: Map<String, String>,
        body: String?,
    ): String {
        val conn = (URL(urlString).openConnection() as HttpURLConnection).apply {
            requestMethod = method
            connectTimeout = CONNECT_TIMEOUT_MS
            readTimeout = READ_TIMEOUT_MS
            doInput = true
            headers.forEach { (k, v) -> setRequestProperty(k, v) }
            if (body != null) {
                doOutput = true
            }
        }

        return try {
            if (body != null) {
                conn.outputStream.use { os ->
                    os.write(body.toByteArray(Charsets.UTF_8))
                }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.let { s ->
                BufferedReader(InputStreamReader(s, Charsets.UTF_8)).use { it.readText() }
            }.orEmpty()
            if (code !in 200..299) {
                val snippet = text.take(160).ifBlank { conn.responseMessage ?: "HTTP error" }
                throw IllegalStateException("API エラー HTTP $code: $snippet")
            }
            text
        } finally {
            conn.disconnect()
        }
    }
}
