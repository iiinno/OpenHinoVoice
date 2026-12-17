package dev.openhinovoice.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import dev.openhinovoice.data.OhvSettings
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.sin

enum class SoundCue {
    RecordingStart,
    RecordingStop,
    Commit,
    Cancel,
    Error,
}

/**
 * Desktop-parity audio cue synthesizer (`classic` / `soft` / `minimal` / `rich`)
 * using `USAGE_MEDIA` + `MODE_STREAM` with safe minimum buffer sizing so short cues
 * always play reliably across Android 12–17 devices (including silent/vibrate ringtone mode).
 */
object SoundCuePlayer {
    private const val TAG = "OhvSoundCue"
    private const val SAMPLE_RATE = 24_000
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "ohv-sound-cue").apply { isDaemon = true }
    }

    fun play(settings: OhvSettings, cue: SoundCue) {
        if (!settings.enableSounds || settings.soundVolume <= 0) return
        val p = settings.soundVolume.coerceIn(0, 100) / 100f
        val vol = p * (0.3f + 0.7f * p)
        val set = settings.soundSet
        executor.execute {
            runCatching { playToneInternal(cue, set, vol) }
                .onFailure { err -> Log.w(TAG, "Failed to play sound cue $cue: ${err.message}") }
        }
    }

    fun playPreview(soundSet: String, volumePercent: Int, cue: SoundCue = SoundCue.Commit) {
        if (volumePercent <= 0) return
        val p = volumePercent.coerceIn(0, 100) / 100f
        val vol = p * (0.3f + 0.7f * p)
        executor.execute {
            runCatching { playToneInternal(cue, soundSet, vol) }
                .onFailure { err -> Log.w(TAG, "Failed to play preview cue: ${err.message}") }
        }
    }

    fun triggerHaptic(context: Context, enabled: Boolean) {
        if (!enabled) return
        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                manager?.defaultVibrator?.vibrate(
                    VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK),
                )
            } else {
                @Suppress("DEPRECATION")
                val vibrator = context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    vibrator?.vibrate(
                        VibrationEffect.createOneShot(14L, VibrationEffect.DEFAULT_AMPLITUDE),
                    )
                }
            }
        }
    }

    private fun playToneInternal(cue: SoundCue, soundSet: String, gain: Float) {
        val notes: List<Pair<Double, Int>> = when (soundSet) {
            "soft" -> when (cue) {
                SoundCue.RecordingStart -> listOf(523.25 to 75, 659.25 to 105)
                SoundCue.RecordingStop -> listOf(587.33 to 70, 440.0 to 95)
                SoundCue.Commit -> listOf(659.25 to 65, 783.99 to 115)
                SoundCue.Cancel -> listOf(392.0 to 100)
                SoundCue.Error -> listOf(293.66 to 100, 246.94 to 130)
            }
            "minimal" -> when (cue) {
                SoundCue.RecordingStart -> listOf(740.0 to 65)
                SoundCue.RecordingStop -> listOf(554.37 to 65)
                SoundCue.Commit -> listOf(880.0 to 75)
                SoundCue.Cancel -> listOf(440.0 to 75)
                SoundCue.Error -> listOf(311.13 to 110)
            }
            "rich" -> when (cue) {
                SoundCue.RecordingStart -> listOf(523.25 to 60, 659.25 to 65, 783.99 to 100)
                SoundCue.RecordingStop -> listOf(783.99 to 55, 587.33 to 90)
                SoundCue.Commit -> listOf(587.33 to 55, 783.99 to 60, 1046.5 to 115)
                SoundCue.Cancel -> listOf(493.88 to 60, 392.0 to 100)
                SoundCue.Error -> listOf(349.23 to 80, 277.18 to 130)
            }
            else -> when (cue) { // classic
                SoundCue.RecordingStart -> listOf(587.33 to 65, 880.0 to 100)
                SoundCue.RecordingStop -> listOf(659.25 to 65, 493.88 to 95)
                SoundCue.Commit -> listOf(698.46 to 60, 987.77 to 110)
                SoundCue.Cancel -> listOf(440.0 to 90)
                SoundCue.Error -> listOf(329.63 to 90, 261.63 to 130)
            }
        }

        val tailPadSamples = (SAMPLE_RATE * 30) / 1000
        val noteSamples = notes.sumOf { (_, ms) -> (SAMPLE_RATE * ms) / 1000 }
        if (noteSamples <= 0) return
        val pcm = ShortArray(noteSamples + tailPadSamples)
        var offset = 0
        val harmonicMix = if (soundSet == "rich") 0.24 else if (soundSet == "soft") 0.06 else 0.14

        for ((freq, ms) in notes) {
            val count = (SAMPLE_RATE * ms) / 1000
            for (i in 0 until count) {
                val t = i.toDouble() / SAMPLE_RATE.toDouble()
                val progress = i.toDouble() / count.coerceAtLeast(1).toDouble()
                val attack = (i.toDouble() / (SAMPLE_RATE * 0.008)).coerceIn(0.0, 1.0)
                val decay = exp(-progress * 2.8)
                val env = attack * decay
                val fundamental = sin(2.0 * PI * freq * t)
                val overtone = sin(4.0 * PI * freq * t) * harmonicMix
                val sample = ((fundamental + overtone) * env * gain * 0.78 * Short.MAX_VALUE)
                    .toInt()
                    .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                if (offset + i < pcm.size) {
                    pcm[offset + i] = sample.toShort()
                }
            }
            offset += count
        }

        val minBuf = AudioTrack.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        ).coerceAtLeast(4096)
        val bufferBytes = maxOf(pcm.size * 2, minBuf)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(SAMPLE_RATE)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            .setTransferMode(AudioTrack.MODE_STREAM)
            .setBufferSizeInBytes(bufferBytes)
            .build()

        try {
            track.play()
            track.write(pcm, 0, pcm.size, AudioTrack.WRITE_BLOCKING)
            val durationMs = (pcm.size * 1000L) / SAMPLE_RATE + 40L
            Thread.sleep(durationMs)
            Log.d(TAG, "Played cue=$cue set=$soundSet gain=$gain samples=${pcm.size}")
        } finally {
            runCatching { track.stop() }
            runCatching { track.release() }
        }
    }
}
