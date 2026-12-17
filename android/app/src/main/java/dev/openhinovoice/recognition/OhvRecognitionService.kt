package dev.openhinovoice.recognition

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Bundle
import android.speech.RecognitionService
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.core.content.ContextCompat
import dev.openhinovoice.audio.VoiceAudioRecorder
import dev.openhinovoice.data.AiFormatterClient
import dev.openhinovoice.data.HistoryEntry
import dev.openhinovoice.data.OhvHistoryStore
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.ffi.OhvEngineClient
import dev.openhinovoice.model.HaasModelManager
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.log10

/**
 * Standard Android OS [RecognitionService] provider backed by OpenHinoVoice
 * (`Haas-ja-v1.0-Ternary` + `HaasStreamingSession`).
 *
 * Allows existing IMEs and Android apps that invoke system voice recognition
 * (`SpeechRecognizer` / `ACTION_RECOGNIZE_SPEECH`) to use OpenHinoVoice
 * completely offline as an external speech recognition provider.
 */
@OptIn(ExperimentalCoroutinesApi::class)
class OhvRecognitionService : RecognitionService() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val engineDispatcher = Dispatchers.IO.limitedParallelism(1)

    private lateinit var preferences: OhvPreferences
    private lateinit var historyStore: OhvHistoryStore
    private lateinit var modelManager: HaasModelManager
    private lateinit var audioRecorder: VoiceAudioRecorder

    private var engineClient: OhvEngineClient? = null
    private var activeSessionJob: Job? = null
    private var audioConsumerJob: Job? = null
    private var audioFrameChannel: Channel<Pair<ShortArray, Float>>? = null

    private val isListening = AtomicBoolean(false)
    private val isCancelled = AtomicBoolean(false)
    private val vadAlreadyCommitted = AtomicBoolean(false)

    override fun onCreate() {
        super.onCreate()
        preferences = OhvPreferences(applicationContext)
        historyStore = OhvHistoryStore(applicationContext)
        modelManager = HaasModelManager(applicationContext)
        audioRecorder = VoiceAudioRecorder(applicationContext)
    }

    override fun onStartListening(recognizerIntent: Intent?, listener: Callback?) {
        listener ?: return

        val hasPermission = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (!hasPermission) {
            runCatching { listener.error(SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS) }
            return
        }

        val modelFile = modelManager.modelFileOrNull()
        if (modelFile == null) {
            runCatching { listener.error(SpeechRecognizer.ERROR_CLIENT) }
            return
        }

        if (!isListening.compareAndSet(false, true)) {
            runCatching { listener.error(SpeechRecognizer.ERROR_RECOGNIZER_BUSY) }
            return
        }

        val wantPartialResults = recognizerIntent?.getBooleanExtra(
            RecognizerIntent.EXTRA_PARTIAL_RESULTS,
            true,
        ) ?: true

        isCancelled.set(false)
        vadAlreadyCommitted.set(false)
        activeSessionJob?.cancel()
        activeSessionJob = serviceScope.launch {
            val settings = preferences.loadSettings()
            val configJson = preferences.toEngineConfigJson(settings)
            val lexicon = preferences.loadLexicon()

            val client = withContext(engineDispatcher) {
                val existing = engineClient
                if (existing != null) {
                    existing.updateConfig(configJson)
                    existing.updateLexicon(lexicon)
                    existing
                } else {
                    OhvEngineClient(configJson).also { created ->
                        created.updateLexicon(lexicon)
                        engineClient = created
                    }
                }
            }

            val loaded = withContext(engineDispatcher) { client.isModelLoaded() }
            if (!loaded) {
                val loadResult = withContext(engineDispatcher) {
                    runCatching { client.loadModel(modelFile.absolutePath) }.getOrNull()
                }
                if (loadResult == null || !loadResult.ok) {
                    isListening.set(false)
                    runCatching { listener.error(SpeechRecognizer.ERROR_CLIENT) }
                    return@launch
                }
            }

            val started = withContext(engineDispatcher) {
                runCatching { client.startSession() }.getOrDefault(false)
            }
            if (!started) {
                isListening.set(false)
                runCatching { listener.error(SpeechRecognizer.ERROR_AUDIO) }
                return@launch
            }

            runCatching { listener.readyForSpeech(Bundle()) }

            val channel = Channel<Pair<ShortArray, Float>>(
                capacity = AUDIO_CHANNEL_CAPACITY,
                onBufferOverflow = BufferOverflow.DROP_OLDEST,
            )
            audioFrameChannel = channel

            var speechStarted = false
            var lastPartial = ""
            var frameCounter = 0

            audioConsumerJob = serviceScope.launch(engineDispatcher) {
                for ((samples, frameRms) in channel) {
                    if (isCancelled.get()) break
                    val result = runCatching { client.pushPcm16(samples) }.getOrNull() ?: continue

                    if (!speechStarted && result.speechActive) {
                        speechStarted = true
                        withContext(Dispatchers.Main.immediate) {
                            runCatching { listener.beginningOfSpeech() }
                        }
                    }

                    frameCounter += 1
                    if (frameCounter % RMS_EMIT_STRIDE_FRAMES == 0 && isListening.get()) {
                        val effectiveRms = if (result.rms > 0f) result.rms else frameRms
                        val rmsDb = normalizedRmsToDb(effectiveRms)
                        withContext(Dispatchers.Main.immediate) {
                            runCatching { listener.rmsChanged(rmsDb) }
                        }
                    }

                    if (result.vadCommitted) {
                        vadAlreadyCommitted.set(true)
                        isListening.set(false)
                        audioRecorder.stop()
                        channel.close()
                        withContext(Dispatchers.Main.immediate) {
                            runCatching { listener.endOfSpeech() }
                            finalizeAndDeliver(listener, result.committedText, result.rawText, 0L)
                        }
                        break
                    } else if (wantPartialResults &&
                        result.partialText.isNotEmpty() &&
                        result.partialText != lastPartial &&
                        isListening.get()
                    ) {
                        lastPartial = result.partialText
                        val partialBundle = buildRecognitionBundle(result.partialText)
                        withContext(Dispatchers.Main.immediate) {
                            runCatching { listener.partialResults(partialBundle) }
                        }
                    }
                }
            }

            audioRecorder.start(
                scope = serviceScope,
                micGain = settings.micGain,
                micSource = settings.micSource,
                onFrame = { pcm16Frame, frameRms ->
                    channel.trySend(pcm16Frame to frameRms)
                },
                onError = {
                    isListening.set(false)
                    isCancelled.set(true)
                    audioRecorder.stop()
                    channel.close()
                    serviceScope.launch(Dispatchers.Main.immediate) {
                        runCatching { listener.error(SpeechRecognizer.ERROR_AUDIO) }
                    }
                },
            )
        }
    }

    override fun onStopListening(listener: Callback?) {
        listener ?: return
        if (!isListening.compareAndSet(true, false)) {
            return
        }
        audioRecorder.stop()
        audioFrameChannel?.close()

        val client = engineClient
        if (client == null) {
            runCatching { listener.endOfSpeech() }
            runCatching { listener.error(SpeechRecognizer.ERROR_CLIENT) }
            return
        }

        activeSessionJob = serviceScope.launch {
            audioConsumerJob?.join()
            if (vadAlreadyCommitted.get() || isCancelled.get()) {
                return@launch
            }

            runCatching { listener.endOfSpeech() }
            val finish = withContext(engineDispatcher) {
                runCatching { client.finishSession() }.getOrNull()
            }
            if (finish == null || !finish.error.isNullOrBlank()) {
                runCatching { listener.error(SpeechRecognizer.ERROR_CLIENT) }
                return@launch
            }
            finalizeAndDeliver(listener, finish.committedText, finish.rawText, finish.elapsedMs)
        }
    }

    override fun onCancel(listener: Callback?) {
        isCancelled.set(true)
        isListening.set(false)
        activeSessionJob?.cancel()
        audioRecorder.stop()
        audioFrameChannel?.close()
        audioFrameChannel = null
        audioConsumerJob?.cancel()
        audioConsumerJob = null

        val client = engineClient
        if (client != null) {
            serviceScope.launch(engineDispatcher) {
                runCatching { client.cancelSession() }
            }
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        val client = engineClient ?: return
        serviceScope.launch(engineDispatcher) {
            runCatching { client.trimMemory(level) }
        }
    }

    override fun onDestroy() {
        isCancelled.set(true)
        isListening.set(false)
        audioRecorder.stop()
        audioFrameChannel?.close()
        audioFrameChannel = null
        audioConsumerJob?.cancel()
        audioConsumerJob = null
        serviceScope.cancel()

        val client = engineClient
        engineClient = null
        runCatching { client?.close() }
        super.onDestroy()
    }

    private suspend fun finalizeAndDeliver(
        listener: Callback,
        committedText: String,
        rawText: String,
        asrMs: Long,
    ) {
        val trimmed = committedText.trim()
        if (trimmed.isEmpty()) {
            runCatching { listener.error(SpeechRecognizer.ERROR_NO_MATCH) }
            return
        }
        val settings = preferences.loadSettings()
        var finalText = trimmed
        var usedAi = false
        var totalMs = asrMs
        if (settings.aiProvider != "local-tier0") {
            val ai = AiFormatterClient.formatIfEnabled(settings, trimmed)
            finalText = ai.text
            usedAi = ai.usedAi
            totalMs += ai.elapsedMs
        }
        if (settings.autoCopy) {
            runCatching {
                val cm = getSystemService(CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("OpenHinoVoice", finalText))
            }
        }
        if (settings.saveHistory) {
            runCatching {
                historyStore.append(
                    HistoryEntry(
                        text = finalText,
                        rawText = rawText.ifBlank { trimmed },
                        elapsedMs = totalMs,
                        source = "OS音声",
                        usedAi = usedAi,
                    ),
                )
            }
        }
        runCatching { listener.results(buildRecognitionBundle(finalText)) }
    }

    private fun buildRecognitionBundle(text: String): Bundle {
        return Bundle().apply {
            putStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION, arrayListOf(text))
            putFloatArray(SpeechRecognizer.CONFIDENCE_SCORES, floatArrayOf(1.0f))
        }
    }

    private fun normalizedRmsToDb(rms: Float): Float {
        if (rms <= 1e-4f) return -2f
        val db = (20.0 * log10(rms.toDouble())).toFloat()
        // Map typical [-40dB, 0dB] into Android's [-2f, 10f] rmsChanged convention.
        return ((db + 40f) * (12f / 40f) - 2f).coerceIn(-2f, 10f)
    }

    companion object {
        private const val AUDIO_CHANNEL_CAPACITY = 64
        private const val RMS_EMIT_STRIDE_FRAMES = 5 // ~10 Hz (every 100 ms)
    }
}
