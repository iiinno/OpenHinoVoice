package dev.openhinovoice.ffi

import dev.openhinovoice.data.LexiconEntry
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.data.OhvSettings
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicLong

object NativeVoiceBridge {

    val isNativeLoaded: Boolean = runCatching {
        System.loadLibrary("ohv_mobile_ffi")
        true
    }.getOrDefault(false)

    @JvmStatic
    external fun nativeCreateEngine(configJson: String): Long

    @JvmStatic
    external fun nativeDestroyEngine(handle: Long)

    @JvmStatic
    external fun nativeLoadModel(handle: Long, modelPath: String): String

    @JvmStatic
    external fun nativeIsModelLoaded(handle: Long): Boolean

    @JvmStatic
    external fun nativeStartSession(handle: Long): Boolean

    @JvmStatic
    external fun nativePushPcm16(handle: Long, samples: ShortArray): String

    @JvmStatic
    external fun nativeFinishSession(handle: Long): String

    @JvmStatic
    external fun nativeCancelSession(handle: Long)

    @JvmStatic
    external fun nativeTrimMemory(handle: Long, level: Int)

    @JvmStatic
    external fun nativeUpdateLexicon(handle: Long, lexiconJson: String): Boolean

    @JvmStatic
    external fun nativeUpdateConfig(handle: Long, configJson: String): Boolean

    @JvmStatic
    external fun nativeGetM3eTokensJson(): String

    fun getM3eTokensJsonSafe(): String {
        if (!isNativeLoaded) return "{}"
        return runCatching { nativeGetM3eTokensJson() }.getOrDefault("{}")
    }
}

data class ModelLoadResult(
    val ok: Boolean,
    val error: String?,
    val loadMs: Long,
)

data class PushAudioResult(
    val state: String,
    val rms: Float,
    val speechActive: Boolean,
    val vadCommitted: Boolean,
    val partialText: String,
    val committedText: String,
    val rawText: String,
    val elapsedMs: Long = 0L,
)

data class FinishSessionResult(
    val committedText: String,
    val rawText: String,
    val elapsedMs: Long,
    val error: String?,
)

class OhvEngineClient(configJson: String = "{}") : AutoCloseable {

    private val lock = Any()
    private val handleRef = AtomicLong(0L)

    init {
        if (NativeVoiceBridge.isNativeLoaded) {
            val handle = runCatching {
                NativeVoiceBridge.nativeCreateEngine(configJson)
            }.getOrDefault(0L)
            handleRef.set(handle)
        }
    }

    val isAvailable: Boolean
        get() = NativeVoiceBridge.isNativeLoaded && handleRef.get() != 0L

    fun loadModel(path: String): ModelLoadResult = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) {
            return ModelLoadResult(
                ok = false,
                error = "Native library ohv_mobile_ffi is not loaded",
                loadMs = 0L,
            )
        }
        return runCatching {
            val json = JSONObject(NativeVoiceBridge.nativeLoadModel(handle, path))
            ModelLoadResult(
                ok = json.optBoolean("ok", false),
                error = json.optNullableString("error"),
                loadMs = json.optLongCompat("load_ms", "loadMs", 0L),
            )
        }.getOrElse { e ->
            ModelLoadResult(ok = false, error = e.message ?: "Failed to load model", loadMs = 0L)
        }
    }

    fun isModelLoaded(): Boolean = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return false
        return runCatching { NativeVoiceBridge.nativeIsModelLoaded(handle) }.getOrDefault(false)
    }

    fun startSession(): Boolean = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return false
        return runCatching { NativeVoiceBridge.nativeStartSession(handle) }.getOrDefault(false)
    }

    fun pushPcm16(samples: ShortArray): PushAudioResult = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) {
            return EMPTY_PUSH_RESULT
        }
        return runCatching {
            val json = JSONObject(NativeVoiceBridge.nativePushPcm16(handle, samples))
            PushAudioResult(
                state = json.optString("state", "idle"),
                rms = json.optDouble("rms", 0.0).toFloat(),
                speechActive = json.optBooleanCompat("speech_active", "speechActive", false),
                vadCommitted = json.optBooleanCompat("vad_committed", "vadCommitted", false),
                partialText = json.optStringCompat("partial_text", "partialText", ""),
                committedText = json.optStringCompat("committed_text", "committedText", ""),
                rawText = json.optStringCompat("raw_text", "rawText", ""),
                elapsedMs = json.optLongCompat("elapsed_ms", "elapsedMs", 0L),
            )
        }.getOrDefault(EMPTY_PUSH_RESULT)
    }

    fun finishSession(): FinishSessionResult = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) {
            return FinishSessionResult(
                committedText = "",
                rawText = "",
                elapsedMs = 0L,
                error = "Native library ohv_mobile_ffi is not loaded",
            )
        }
        return runCatching {
            val json = JSONObject(NativeVoiceBridge.nativeFinishSession(handle))
            FinishSessionResult(
                committedText = json.optStringCompat("committed_text", "committedText", ""),
                rawText = json.optStringCompat("raw_text", "rawText", ""),
                elapsedMs = json.optLongCompat("elapsed_ms", "elapsedMs", 0L),
                error = json.optNullableString("error"),
            )
        }.getOrElse { e ->
            FinishSessionResult(
                committedText = "",
                rawText = "",
                elapsedMs = 0L,
                error = e.message ?: "Failed to finish session",
            )
        }
    }

    fun cancelSession() {
        synchronized(lock) {
            val handle = handleRef.get()
            if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return
            runCatching { NativeVoiceBridge.nativeCancelSession(handle) }
        }
    }

    fun trimMemory(level: Int) {
        synchronized(lock) {
            val handle = handleRef.get()
            if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return
            runCatching { NativeVoiceBridge.nativeTrimMemory(handle, level) }
        }
    }

    fun updateLexicon(entries: List<LexiconEntry>): Boolean = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return false
        val json = OhvPreferences.encodeLexiconJson(entries)
        return runCatching { NativeVoiceBridge.nativeUpdateLexicon(handle, json) }.getOrDefault(false)
    }

    fun updateConfig(configJson: String): Boolean = synchronized(lock) {
        val handle = handleRef.get()
        if (!NativeVoiceBridge.isNativeLoaded || handle == 0L) return false
        return runCatching { NativeVoiceBridge.nativeUpdateConfig(handle, configJson) }.getOrDefault(false)
    }

    fun updateConfig(settings: OhvSettings): Boolean =
        updateConfig(OhvPreferences.encodeEngineConfigJson(settings))

    fun getM3eTokensJson(): String = NativeVoiceBridge.getM3eTokensJsonSafe()

    override fun close() = synchronized(lock) {
        val handle = handleRef.getAndSet(0L)
        if (NativeVoiceBridge.isNativeLoaded && handle != 0L) {
            runCatching { NativeVoiceBridge.nativeDestroyEngine(handle) }
        }
    }

    companion object {
        private val EMPTY_PUSH_RESULT = PushAudioResult(
            state = "unavailable",
            rms = 0f,
            speechActive = false,
            vadCommitted = false,
            partialText = "",
            committedText = "",
            rawText = "",
        )
    }
}

private fun JSONObject.optNullableString(key: String): String? {
    if (!has(key) || isNull(key)) return null
    val value = optString(key, "")
    return value.ifEmpty { null }
}

private fun JSONObject.optStringCompat(snakeKey: String, camelKey: String, fallback: String): String =
    when {
        has(snakeKey) && !isNull(snakeKey) -> optString(snakeKey, fallback)
        has(camelKey) && !isNull(camelKey) -> optString(camelKey, fallback)
        else -> fallback
    }

private fun JSONObject.optBooleanCompat(snakeKey: String, camelKey: String, fallback: Boolean): Boolean =
    when {
        has(snakeKey) && !isNull(snakeKey) -> optBoolean(snakeKey, fallback)
        has(camelKey) && !isNull(camelKey) -> optBoolean(camelKey, fallback)
        else -> fallback
    }

private fun JSONObject.optLongCompat(snakeKey: String, camelKey: String, fallback: Long): Long =
    when {
        has(snakeKey) && !isNull(snakeKey) -> optLong(snakeKey, fallback)
        has(camelKey) && !isNull(camelKey) -> optLong(camelKey, fallback)
        else -> fallback
    }
