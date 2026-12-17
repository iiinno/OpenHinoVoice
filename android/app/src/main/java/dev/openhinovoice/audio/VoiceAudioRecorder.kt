package dev.openhinovoice.audio

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.core.content.ContextCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.math.tanh

class VoiceAudioRecorder(context: Context) {

    private val appContext = context.applicationContext
    private val isRecording = AtomicBoolean(false)

    @Volatile
    private var captureJob: Job? = null

    private val _rmsFlow = MutableStateFlow(0f)
    val rmsFlow: StateFlow<Float> = _rmsFlow.asStateFlow()

    @SuppressLint("MissingPermission")
    fun start(
        scope: CoroutineScope,
        micGain: Float = 1.8f,
        micSource: String = "mic",
        onFrame: (ShortArray, Float) -> Unit,
        onError: (String) -> Unit,
    ) {
        if (!hasRecordPermission()) {
            onError("RECORD_AUDIO permission not granted")
            return
        }
        if (!isRecording.compareAndSet(false, true)) {
            return
        }

        val minBufBytes = AudioRecord.getMinBufferSize(SAMPLE_RATE_HZ, CHANNEL_CONFIG, AUDIO_FORMAT)
        if (minBufBytes == AudioRecord.ERROR || minBufBytes == AudioRecord.ERROR_BAD_VALUE) {
            isRecording.set(false)
            onError("AudioRecord does not support 16kHz mono PCM16 (code=$minBufBytes)")
            return
        }

        val bufferSizeBytes = maxOf(minBufBytes, FRAME_SAMPLES * BYTES_PER_SAMPLE * 4)
        val effectiveGain = micGain.coerceIn(0.5f, 4.0f)
        val audioSource = when (micSource) {
            "voice_recognition" -> MediaRecorder.AudioSource.VOICE_RECOGNITION
            else -> MediaRecorder.AudioSource.MIC
        }

        captureJob = scope.launch(Dispatchers.IO) {
            var recorder: AudioRecord? = null
            var smoothedRms = 0f
            try {
                recorder = AudioRecord(
                    audioSource,
                    SAMPLE_RATE_HZ,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT,
                    bufferSizeBytes,
                )

                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    onError("Failed to initialize AudioRecord")
                    return@launch
                }

                recorder.startRecording()

                val frameBuffer = ShortArray(FRAME_SAMPLES)
                while (isActive && isRecording.get()) {
                    var offset = 0
                    var readFailed = false
                    while (offset < FRAME_SAMPLES && isActive && isRecording.get()) {
                        val read = recorder.read(
                            frameBuffer,
                            offset,
                            FRAME_SAMPLES - offset,
                            AudioRecord.READ_BLOCKING,
                        )
                        if (read < 0) {
                            onError("AudioRecord read error (code=$read)")
                            readFailed = true
                            break
                        }
                        if (read == 0) continue
                        offset += read
                    }

                    if (readFailed) break
                    if (offset < FRAME_SAMPLES) break

                    if (abs(effectiveGain - 1.0f) > 0.01f) {
                        for (i in frameBuffer.indices) {
                            val scaled = (frameBuffer[i] / 32768.0) * effectiveGain
                            val limited = if (abs(scaled) > 0.85) tanh(scaled) else scaled
                            frameBuffer[i] = (limited * 32767.0).toInt().coerceIn(-32768, 32767).toShort()
                        }
                    }

                    val rawRms = computeNormalizedRms(frameBuffer)
                    val alpha = if (rawRms > smoothedRms) RMS_ATTACK_ALPHA else RMS_DECAY_ALPHA
                    smoothedRms = (smoothedRms + alpha * (rawRms - smoothedRms)).coerceIn(0f, 1f)
                    _rmsFlow.value = smoothedRms

                    onFrame(frameBuffer.copyOf(), smoothedRms)
                }
            } catch (e: SecurityException) {
                onError("Microphone permission denied: ${e.message ?: "SecurityException"}")
            } catch (e: IllegalStateException) {
                onError("AudioRecord illegal state: ${e.message ?: "IllegalStateException"}")
            } catch (e: Exception) {
                if (isRecording.get()) {
                    onError("Audio capture failed: ${e.message ?: e::class.java.simpleName}")
                }
            } finally {
                isRecording.set(false)
                _rmsFlow.value = 0f
                recorder?.let { rec ->
                    runCatching {
                        if (rec.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                            rec.stop()
                        }
                    }
                    runCatching { rec.release() }
                }
            }
        }
    }

    fun stop() {
        isRecording.set(false)
        captureJob?.cancel()
        captureJob = null
        _rmsFlow.value = 0f
    }

    private fun hasRecordPermission(): Boolean {
        return ContextCompat.checkSelfPermission(
            appContext,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
    }

    private fun computeNormalizedRms(samples: ShortArray): Float {
        if (samples.isEmpty()) return 0f
        var sumSq = 0.0
        for (sample in samples) {
            val normalized = sample / 32768.0
            sumSq += normalized * normalized
        }
        return sqrt(sumSq / samples.size).toFloat().coerceIn(0f, 1f)
    }

    companion object {
        const val SAMPLE_RATE_HZ = 16_000
        const val FRAME_DURATION_MS = 20
        const val FRAME_SAMPLES = SAMPLE_RATE_HZ * FRAME_DURATION_MS / 1000 // 320 shorts
        private const val BYTES_PER_SAMPLE = 2
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
        private const val RMS_ATTACK_ALPHA = 0.55f
        private const val RMS_DECAY_ALPHA = 0.25f
    }
}
