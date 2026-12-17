package dev.openhinovoice.data

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray
import org.json.JSONObject

data class LexiconEntry(
    val reading: String,
    val surface: String,
)

data class OhvSettings(
    val themeMode: String = "system",
    val vadAutoCommit: Boolean = true,
    val vadSilenceMs: Int = 900,
    val vadThreshold: Float = 0.015f,
    val enableFormatter: Boolean = true,
    val enableHaptics: Boolean = true,
    val autoStartOnImeOpen: Boolean = true,
    val autoReturnToPreviousIme: Boolean = true,
)

class OhvPreferences(context: Context) {

    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadSettings(): OhvSettings {
        val defaults = OhvSettings()
        return OhvSettings(
            themeMode = prefs.getString(KEY_THEME_MODE, defaults.themeMode) ?: defaults.themeMode,
            vadAutoCommit = prefs.getBoolean(KEY_VAD_AUTO_COMMIT, defaults.vadAutoCommit),
            vadSilenceMs = prefs.getInt(KEY_VAD_SILENCE_MS, defaults.vadSilenceMs),
            vadThreshold = prefs.getFloat(KEY_VAD_THRESHOLD, defaults.vadThreshold),
            enableFormatter = prefs.getBoolean(KEY_ENABLE_FORMATTER, defaults.enableFormatter),
            enableHaptics = prefs.getBoolean(KEY_ENABLE_HAPTICS, defaults.enableHaptics),
            autoStartOnImeOpen = prefs.getBoolean(
                KEY_AUTO_START_ON_IME_OPEN,
                defaults.autoStartOnImeOpen,
            ),
            autoReturnToPreviousIme = prefs.getBoolean(
                KEY_AUTO_RETURN_TO_PREVIOUS_IME,
                defaults.autoReturnToPreviousIme,
            ),
        )
    }

    fun saveSettings(settings: OhvSettings) {
        prefs.edit()
            .putString(KEY_THEME_MODE, settings.themeMode)
            .putBoolean(KEY_VAD_AUTO_COMMIT, settings.vadAutoCommit)
            .putInt(KEY_VAD_SILENCE_MS, settings.vadSilenceMs)
            .putFloat(KEY_VAD_THRESHOLD, settings.vadThreshold)
            .putBoolean(KEY_ENABLE_FORMATTER, settings.enableFormatter)
            .putBoolean(KEY_ENABLE_HAPTICS, settings.enableHaptics)
            .putBoolean(KEY_AUTO_START_ON_IME_OPEN, settings.autoStartOnImeOpen)
            .putBoolean(KEY_AUTO_RETURN_TO_PREVIOUS_IME, settings.autoReturnToPreviousIme)
            .apply()
    }

    fun loadLexicon(): List<LexiconEntry> {
        val raw = prefs.getString(KEY_LEXICON_JSON, null) ?: return emptyList()
        return runCatching {
            val array = JSONArray(raw)
            buildList(array.length()) {
                for (i in 0 until array.length()) {
                    val obj = array.optJSONObject(i) ?: continue
                    val reading = obj.optString("reading", "").trim()
                    val surface = obj.optString("surface", "").trim()
                    if (reading.isNotEmpty() && surface.isNotEmpty()) {
                        add(LexiconEntry(reading = reading, surface = surface))
                    }
                }
            }
        }.getOrDefault(emptyList())
    }

    fun saveLexicon(entries: List<LexiconEntry>) {
        prefs.edit()
            .putString(KEY_LEXICON_JSON, toLexiconJson(entries))
            .apply()
    }

    fun toEngineConfigJson(settings: OhvSettings): String = encodeEngineConfigJson(settings)

    fun toLexiconJson(entries: List<LexiconEntry>): String = encodeLexiconJson(entries)

    companion object {
        private const val PREFS_NAME = "ohv_preferences"
        private const val KEY_THEME_MODE = "theme_mode"
        private const val KEY_VAD_AUTO_COMMIT = "vad_auto_commit"
        private const val KEY_VAD_SILENCE_MS = "vad_silence_ms"
        private const val KEY_VAD_THRESHOLD = "vad_threshold"
        private const val KEY_ENABLE_FORMATTER = "enable_formatter"
        private const val KEY_ENABLE_HAPTICS = "enable_haptics"
        private const val KEY_AUTO_START_ON_IME_OPEN = "auto_start_on_ime_open"
        private const val KEY_AUTO_RETURN_TO_PREVIOUS_IME = "auto_return_to_previous_ime"
        private const val KEY_LEXICON_JSON = "lexicon_json"

        fun encodeEngineConfigJson(settings: OhvSettings): String {
            return JSONObject()
                .put("vad_auto_commit", settings.vadAutoCommit)
                .put("vad_silence_ms", settings.vadSilenceMs)
                .put("vad_threshold", settings.vadThreshold.toDouble())
                .put("enable_formatter", settings.enableFormatter)
                .toString()
        }

        fun encodeLexiconJson(entries: List<LexiconEntry>): String {
            val array = JSONArray()
            for (entry in entries) {
                val reading = entry.reading.trim()
                val surface = entry.surface.trim()
                if (reading.isEmpty() || surface.isEmpty()) continue
                array.put(
                    JSONObject()
                        .put("reading", reading)
                        .put("surface", surface)
                )
            }
            return array.toString()
        }
    }
}
