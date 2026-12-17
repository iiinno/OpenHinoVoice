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

class HaasModelManager(context: Context) {

    private val modelsDir = File(context.applicationContext.filesDir, "models")
    private val modelFile = File(modelsDir, MODEL_FILENAME)
    private val partFile = File(modelsDir, "$MODEL_FILENAME.part")

    private val isDownloading = AtomicBoolean(false)
    private val cancelRequested = AtomicBoolean(false)
    private val activeConnection = AtomicReference<HttpURLConnection?>(null)

    private val _state = MutableStateFlow<ModelState>(ModelState.NotDownloaded)
    val state: StateFlow<ModelState> = _state.asStateFlow()

    init {
        refreshState()
    }

    fun refreshState() {
        if (isDownloading.get()) return
        val existing = modelFileOrNull()
        _state.value = if (existing != null) {
            ModelState.Ready(file = existing, sizeBytes = existing.length())
        } else {
            ModelState.NotDownloaded
        }
    }

    fun modelFileOrNull(): File? {
        return if (modelFile.exists() && modelFile.isFile && modelFile.length() > 0L) {
            modelFile
        } else {
            null
        }
    }

    suspend fun downloadModel() = withContext(Dispatchers.IO) {
        if (!isDownloading.compareAndSet(false, true)) return@withContext
        cancelRequested.set(false)

        try {
            if (!modelsDir.exists() && !modelsDir.mkdirs()) {
                throw IOException("Failed to create models directory: ${modelsDir.absolutePath}")
            }
            if (partFile.exists()) {
                partFile.delete()
            }

            _state.value = ModelState.Downloading(
                bytesRead = 0L,
                totalBytes = MODEL_EXPECTED_BYTES,
                progress = 0f,
            )

            val connection = openFollowingRedirects(MODEL_URL)
            activeConnection.set(connection)

            val contentLength = connection.contentLengthLong.takeIf { it > 0L } ?: MODEL_EXPECTED_BYTES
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
                            _state.value = ModelState.Downloading(
                                bytesRead = bytesReadTotal,
                                totalBytes = contentLength,
                                progress = progress,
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

            _state.value = ModelState.Verifying
            val actualSha256 = digest.digest().joinToString("") { "%02x".format(it) }
            if (!actualSha256.equals(MODEL_SHA256, ignoreCase = true)) {
                partFile.delete()
                _state.value = ModelState.Error(
                    "SHA-256 verification failed (expected $MODEL_SHA256, got $actualSha256)"
                )
                return@withContext
            }

            if (modelFile.exists() && !modelFile.delete()) {
                throw IOException("Failed to replace existing model file")
            }
            if (!partFile.renameTo(modelFile)) {
                throw IOException("Failed to move verified model file into place")
            }

            _state.value = ModelState.Ready(
                file = modelFile,
                sizeBytes = modelFile.length(),
            )
        } catch (e: CancellationException) {
            partFile.delete()
            _state.value = ModelState.NotDownloaded
            throw e
        } catch (e: Exception) {
            partFile.delete()
            if (cancelRequested.get()) {
                _state.value = ModelState.NotDownloaded
            } else {
                _state.value = ModelState.Error(e.message ?: "Model download failed")
            }
        } finally {
            activeConnection.getAndSet(null)?.disconnect()
            isDownloading.set(false)
        }
    }

    fun cancelDownload() {
        cancelRequested.set(true)
        activeConnection.getAndSet(null)?.disconnect()
        if (!isDownloading.get()) {
            partFile.delete()
            refreshState()
        }
    }

    fun deleteModel() {
        cancelDownload()
        if (partFile.exists()) partFile.delete()
        if (modelFile.exists()) modelFile.delete()
        _state.value = ModelState.NotDownloaded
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
        const val MODEL_ID = "haas-ja-v1.0-ternary"
        const val MODEL_FILENAME = "haas-ja-ternary.safetensors"
        const val MODEL_URL =
            "https://huggingface.co/StudioYebisu-ship-it/Haas-ja-v1.0-Ternary/resolve/main/haas-ja-ternary.safetensors"
        const val MODEL_SHA256 =
            "d213d05ce39b86a345ed165eec036d3620b040c0945ca66508297b98d3b5d84f"
        const val MODEL_EXPECTED_BYTES = 174_627_045L

        private const val BUFFER_SIZE_BYTES = 64 * 1024
        private const val MAX_REDIRECTS = 10
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 30_000
        private const val PROGRESS_EMIT_INTERVAL_MS = 80L
    }
}
