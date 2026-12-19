package dev.openhinovoice.model

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

sealed interface ModelState {
    data object NotDownloaded : ModelState
    data class Downloading(
        val bytesRead: Long,
        val totalBytes: Long,
        val progress: Float,
    ) : ModelState
    data object Verifying : ModelState
    data class Ready(
        val file: File,
        val sizeBytes: Long,
    ) : ModelState
    data class Error(val message: String) : ModelState
}

data class HaasModelSpec(
    val id: String,
    val displayName: String,
    val subtitle: String,
    val sizeLabel: String,
    val accuracyNote: String,
    val filename: String,
    val url: String,
    val sha256: String,
    val expectedBytes: Long,
    val recommended: Boolean = false,
)

class HaasModelManager(context: Context) {

    private val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val modelsDir = File(context.applicationContext.filesDir, "models")

    private val isDownloading = AtomicBoolean(false)
    private val downloadingModelId = AtomicReference<String?>(null)
    private val cancelRequested = AtomicBoolean(false)
    private val activeConnection = AtomicReference<HttpURLConnection?>(null)

    private val _activeModelId = MutableStateFlow(resolveInitialModelId())
    val activeModelId: StateFlow<String> = _activeModelId.asStateFlow()

    private val _modelStates = MutableStateFlow<Map<String, ModelState>>(emptyMap())
    val modelStates: StateFlow<Map<String, ModelState>> = _modelStates.asStateFlow()

    private val _state = MutableStateFlow<ModelState>(ModelState.NotDownloaded)
    val state: StateFlow<ModelState> = _state.asStateFlow()

    val activeModel: HaasModelSpec
        get() = findSpec(_activeModelId.value) ?: DEFAULT_MODEL_SPEC

    init {
        refreshState()
    }

    private fun resolveInitialModelId(): String {
        val saved = prefs.getString(KEY_ACTIVE_MODEL_ID, null)
        if (saved != null && findSpec(saved) != null) {
            return saved
        }
        val legacyFile = File(modelsDir, MODEL_FILENAME)
        if (legacyFile.exists() && legacyFile.isFile && legacyFile.length() > 0L) {
            return MODEL_ID_V10_TERNARY
        }
        return DEFAULT_MODEL_ID
    }

    private fun modelFileFor(spec: HaasModelSpec): File = File(modelsDir, spec.filename)
    private fun partFileFor(spec: HaasModelSpec): File = File(modelsDir, "${spec.filename}.part")

    private fun setModelState(modelId: String, next: ModelState) {
        val updated = _modelStates.value.toMutableMap()
        updated[modelId] = next
        _modelStates.value = updated
        if (modelId == _activeModelId.value) {
            _state.value = next
        }
    }

    fun selectModel(modelId: String): Boolean {
        val spec = findSpec(modelId) ?: return false
        prefs.edit().putString(KEY_ACTIVE_MODEL_ID, spec.id).apply()
        _activeModelId.value = spec.id
        _state.value = _modelStates.value[spec.id] ?: diskStateFor(spec)
        return true
    }

    private fun diskStateFor(spec: HaasModelSpec): ModelState {
        val existing = modelFileFor(spec)
        return if (existing.exists() && existing.isFile && existing.length() > 0L) {
            ModelState.Ready(file = existing, sizeBytes = existing.length())
        } else {
            ModelState.NotDownloaded
        }
    }

    fun refreshState() {
        val inFlightId = downloadingModelId.get()
        val currentMap = _modelStates.value
        val nextMap = LinkedHashMap<String, ModelState>(SUPPORTED_MODELS.size)
        for (spec in SUPPORTED_MODELS) {
            nextMap[spec.id] = if (isDownloading.get() && spec.id == inFlightId) {
                currentMap[spec.id] ?: diskStateFor(spec)
            } else {
                diskStateFor(spec)
            }
        }
        _modelStates.value = nextMap
        _state.value = nextMap[_activeModelId.value] ?: ModelState.NotDownloaded
    }

    fun modelFileOrNull(): File? = modelFileOrNull(_activeModelId.value)

    fun modelFileOrNull(modelId: String): File? {
        val spec = findSpec(modelId) ?: return null
        val file = modelFileFor(spec)
        return if (file.exists() && file.isFile && file.length() > 0L) {
            file
        } else {
            null
        }
    }

    suspend fun downloadModel(modelId: String = _activeModelId.value) = withContext(Dispatchers.IO) {
        val spec = findSpec(modelId) ?: return@withContext
        if (!isDownloading.compareAndSet(false, true)) return@withContext
        downloadingModelId.set(spec.id)
        cancelRequested.set(false)

        val targetFile = modelFileFor(spec)
        val partFile = partFileFor(spec)

        try {
            if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                throw IOException("Failed to create models directory: ${modelsDir.absolutePath}")
            }
            if (partFile.exists()) {
                partFile.delete()
            }

            setModelState(
                spec.id,
                ModelState.Downloading(
                    bytesRead = 0L,
                    totalBytes = spec.expectedBytes,
                    progress = 0f,
                ),
            )

            val connection = openFollowingRedirects(spec.url)
            activeConnection.set(connection)

            val contentLength = connection.contentLengthLong.takeIf { it > 0L } ?: spec.expectedBytes
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(BUFFER_SIZE_BYTES)
            var bytesReadTotal = 0L
            var lastEmitMs = 0L

            connection.inputStream.use { input ->
                FileOutputStream(partFile).use { output ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        if (cancelRequested.get()) {
                            throw CancellationException("Download cancelled")
                        }

                        val read = input.read(buffer)
                        if (read == -1) break

                        output.write(buffer, 0, read)
                        digest.update(buffer, 0, read)
                        bytesReadTotal += read

                        val now = System.currentTimeMillis()
                        if (now - lastEmitMs >= PROGRESS_EMIT_INTERVAL_MS || bytesReadTotal >= contentLength) {
                            lastEmitMs = now
                            val progress = if (contentLength > 0L) {
                                (bytesReadTotal.toFloat() / contentLength.toFloat()).coerceIn(0f, 1f)
                            } else {
                                0f
                            }
                            setModelState(
                                spec.id,
                                ModelState.Downloading(
                                    bytesRead = bytesReadTotal,
                                    totalBytes = contentLength,
                                    progress = progress,
                                ),
                            )
                        }
                    }
                    output.fd.sync()
                }
            }

            currentCoroutineContext().ensureActive()
            if (cancelRequested.get()) {
                throw CancellationException("Download cancelled")
            }

            setModelState(spec.id, ModelState.Verifying)
            val actualSha256 = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualSha256.equals(spec.sha256, ignoreCase = true)) {
                partFile.delete()
                setModelState(
                    spec.id,
                    ModelState.Error(
                        "SHA-256 verification failed (expected ${spec.sha256}, got $actualSha256)"
                    ),
                )
                return@withContext
            }

            if (targetFile.exists() && !targetFile.delete()) {
                throw IOException("Failed to replace existing model file")
            }
            if (!partFile.renameTo(targetFile)) {
                throw IOException("Failed to move verified model file into place")
            }

            setModelState(
                spec.id,
                ModelState.Ready(
                    file = targetFile,
                    sizeBytes = targetFile.length(),
                ),
            )
        } catch (e: CancellationException) {
            partFile.delete()
            setModelState(spec.id, diskStateFor(spec))
            throw e
        } catch (e: Exception) {
            partFile.delete()
            if (cancelRequested.get()) {
                setModelState(spec.id, diskStateFor(spec))
            } else {
                setModelState(spec.id, ModelState.Error(e.message ?: "Model download failed"))
            }
        } finally {
            activeConnection.getAndSet(null)?.disconnect()
            downloadingModelId.set(null)
            isDownloading.set(false)
        }
    }

    fun cancelDownload(modelId: String? = null) {
        val currentId = downloadingModelId.get()
        if (modelId != null && currentId != null && currentId != modelId) {
            return
        }
        cancelRequested.set(true)
        activeConnection.getAndSet(null)?.disconnect()
        if (!isDownloading.get()) {
            val targetSpec = if (modelId != null) findSpec(modelId) else activeModel
            targetSpec?.let { partFileFor(it).delete() }
            refreshState()
        }
    }

    fun deleteModel(modelId: String = _activeModelId.value) {
        val spec = findSpec(modelId) ?: return
        cancelDownload(spec.id)
        val partFile = partFileFor(spec)
        val targetFile = modelFileFor(spec)
        if (partFile.exists()) partFile.delete()
        if (targetFile.exists()) targetFile.delete()
        setModelState(spec.id, ModelState.NotDownloaded)
    }

    private fun openFollowingRedirects(initialUrl: String): HttpURLConnection {
        var currentUrl = initialUrl
        repeat(MAX_REDIRECTS) {
            if (cancelRequested.get()) {
                throw CancellationException("Download cancelled")
            }
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                instanceFollowRedirects = false
                requestMethod = "GET"
                connectTimeout = CONNECT_TIMEOUT_MS
                readTimeout = READ_TIMEOUT_MS
                setRequestProperty("User-Agent", "OpenHinoVoice-Android/1.0")
            }
            activeConnection.set(conn)

            val code = conn.responseCode
            when (code) {
                HttpURLConnection.HTTP_OK -> return conn
                HttpURLConnection.HTTP_MOVED_PERM,
                HttpURLConnection.HTTP_MOVED_TEMP,
                HttpURLConnection.HTTP_SEE_OTHER,
                307,
                308 -> {
                    val location = conn.getHeaderField("Location")
                    conn.disconnect()
                    if (location.isNullOrBlank()) {
                        throw IOException("Redirect ($code) missing Location header")
                    }
                    currentUrl = URL(URL(currentUrl), location).toString()
                }
                else -> {
                    conn.disconnect()
                    throw IOException("HTTP $code while downloading model")
                }
            }
        }
        throw IOException("Too many redirects (>$MAX_REDIRECTS) while downloading model")
    }

    companion object {
        // Legacy v1.0 constants retained for backwards compatibility.
        const val MODEL_ID = "haas-ja-v1.0-ternary"
        const val MODEL_FILENAME = "haas-ja-ternary.safetensors"
        const val MODEL_URL =
            "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/haas-ja-ternary.safetensors"
        const val MODEL_SHA256 =
            "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f"
        const val MODEL_EXPECTED_BYTES = 174_627_045L

        const val MODEL_ID_V10_TERNARY = MODEL_ID
        const val MODEL_ID_V15_TERNARY = "haas-ja-v1.5-ternary"
        const val MODEL_ID_V15_Q4 = "haas-ja-v1.5-q4"
        const val DEFAULT_MODEL_ID = MODEL_ID_V15_TERNARY

        val V15_TERNARY_SPEC = HaasModelSpec(
            id = MODEL_ID_V15_TERNARY,
            displayName = "Haas-ja-v1.5 Ternary",
            subtitle = "StudioYebisu · v1.5 · 3値量子化",
            sizeLabel = "168.1 MB",
            accuracyNote = "軽量・高速のおすすめモデル。Verbatim / Intended モードに対応。",
            filename = "haas-ja-v1.5-ternary.safetensors",
            url = "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit/resolve/main/output/haas-ja-ternary.safetensors",
            sha256 = "7336e3c5430803d504587f0365b16488f444116f6c6b8f087c57ceb62f0ab1c7",
            expectedBytes = 176_211_094L,
            recommended = true,
        )

        val V15_Q4_SPEC = HaasModelSpec(
            id = MODEL_ID_V15_Q4,
            displayName = "Haas-ja-v1.5 Q4",
            subtitle = "StudioYebisu · v1.5 · 4-bit 量子化",
            sizeLabel = "322.9 MB",
            accuracyNote = "Ternary より高精度。メモリに余裕がある端末向け。Verbatim / Intended モードに対応。",
            filename = "haas-ja-v1.5-q4.safetensors",
            url = "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.5-Ternary-4bit/resolve/main/output/haas-ja-q4.safetensors",
            sha256 = "559901173f1b651fea2d6c776d3eef2b1b69a857b7a31cb7043a38c05c62443f",
            expectedBytes = 338_528_822L,
            recommended = false,
        )

        val V10_TERNARY_SPEC = HaasModelSpec(
            id = MODEL_ID_V10_TERNARY,
            displayName = "Haas-ja-v1.0 Ternary",
            subtitle = "StudioYebisu · v1.0 · 3値量子化",
            sizeLabel = "166.5 MB",
            accuracyNote = "既存の v1.0 軽量互換モデル。",
            filename = MODEL_FILENAME,
            url = MODEL_URL,
            sha256 = MODEL_SHA256,
            expectedBytes = MODEL_EXPECTED_BYTES,
            recommended = false,
        )

        val DEFAULT_MODEL_SPEC = V15_TERNARY_SPEC

        val SUPPORTED_MODELS: List<HaasModelSpec> = listOf(
            V15_TERNARY_SPEC,
            V15_Q4_SPEC,
            V10_TERNARY_SPEC,
        )

        fun findSpec(modelId: String): HaasModelSpec? = SUPPORTED_MODELS.find { it.id == modelId }

        private const val PREFS_NAME = "ohv_model_prefs"
        private const val KEY_ACTIVE_MODEL_ID = "active_model_id"

        private const val BUFFER_SIZE_BYTES = 64 * 1024
        private const val MAX_REDIRECTS = 10
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 30_000
        private const val PROGRESS_EMIT_INTERVAL_MS = 80L
    }
}
