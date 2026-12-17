package dev.openhinovoice.audio

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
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
 * with quadratic volume curve and unified haptic feedback helper for Home & IME.
 */
object SoundCuePlayer {
    private const val SAMPLE_RATE = 24_000
    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "ohv-sound-cue").apply { isDaemon = true }
    }

    fun play(settings: OhvSettings, cue: SoundCue) {
        if (!settings.enableSounds || settings.soundVolume <= 0) return
        val vol = (settings.soundVolume.coerceIn(0, 100) / 100f).let { it * it }
        val set = settings.soundSet
        executor.execute {
            runCatching { playToneInternal(cue, set, vol) }
        }
    }

    fun playPreview(soundSet: String, volumePercent: Int, cue: SoundCue = SoundCue.Commit) {
        if (volumePercent <= 0) return
        val vol = (volumePercent.coerceIn(0, 100) / 100f).let { it * it }
        executor.execute {
            runCatching { playToneInternal(cue, soundSet, vol) }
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
                SoundCue.RecordingStart -> listOf(523.25 to 65, 659.25 to 85)
                SoundCue.RecordingStop -> listOf(587.33 to 60, 440.0 to 80)
                SoundCue.Commit -> listOf(659.25 to 55, 783.99 to 95)
                SoundCue.Cancel -> listOf(392.0 to 85)
                SoundCue.Error -> listOf(293.66 to 90, 246.94 to 110)
            }
            "minimal" -> when (cue) {
                SoundCue.RecordingStart -> listOf(740.0 to 45)
                SoundCue.RecordingStop -> listOf(554.37 to 45)
                SoundCue.Commit -> listOf(880.0 to 50)
                SoundCue.Cancel -> listOf(440.0 to 55)
                SoundCue.Error -> listOf(311.13 to 90)
            }
            "rich" -> when (cue) {
                SoundCue.RecordingStart -> listOf(523.25 to 50, 659.25 to 55, 783.99 to 80)
                SoundCue.RecordingStop -> listOf(783.99 to 45, 587.33 to 75)
                SoundCue.Commit -> listOf(587.33 to 45, 783.99 to 50, 1046.5 to 95)
                SoundCue.Cancel -> listOf(493.88 to 50, 392.0 to 85)
                SoundCue.Error -> listOf(349.23 to 70, 277.18 to 110)
            }
            else -> when (cue) { // classic
                SoundCue.RecordingStart -> listOf(587.33 to 55, 880.0 to 80)
                SoundCue.RecordingStop -> listOf(659.25 to 55, 493.88 to 75)
                SoundCue.Commit -> listOf(698.46 to 50, 987.77 to 85)
                SoundCue.Cancel -> listOf(440.0 to 70)
                SoundCue.Error -> listOf(329.63 to 80, 261.63 to 110)
            }
        }

        val totalSamples = notes.sumOf { (_, ms) -> (SAMPLE_RATE * ms) / 1000 }
        if (totalSamples <= 0) return
        val pcm = ShortArray(totalSamples)
        var offset = 0
        val harmonicMix = if (soundSet == "rich") 0.22 else if (soundSet == "soft") 0.05 else 0.12

        for ((freq, ms) in notes) {
            val count = (SAMPLE_RATE * ms) / 1000
            for (i in 0 until count) {
                val t = i.toDouble() / SAMPLE_RATE.toDouble()
                val progress = i.toDouble() / count.coerceAtLeast(1).toDouble()
                val attack = (i.toDouble() / (SAMPLE_RATE * 0.008)).coerceIn(0.0, 1.0)
                val decay = exp(-progress * 3.2)
                val env = attack * decay
                val fundamental = sin(2.0 * PI * freq * t)
                val overtone = sin(4.0 * PI * freq * t) * harmonicMix
                val sample = ((fundamental + overtone) * env * gain * 0.45 * Short.MAX_VALUE)
                    .toInt()
                    .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                if (offset + i < pcm.size) {
                    pcm[offset + i] = sample.toShort()
                }
            }
            offset += count
        }

        val byteSize = pcm.size * 2
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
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
            .setTransferMode(AudioTrack.MODE_STATIC)
            .setBufferSizeInBytes(byteSize)
            .build()

        try {
            track.write(pcm, 0, pcm.size)
            track.play()
            val durationMs = (pcm.size * 1000L) / SAMPLE_RATE + 25L
            Thread.sleep(durationMs)
        } finally {
            runCatching { track.stop() }
            runCatching { track.release() }
        }
    }
}
