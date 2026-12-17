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
    // Voice & VAD
    val micGain: Float = 1.8f,
    val micSource: String = "mic",
    val vadAutoCommit: Boolean = true,
    val vadSilenceMs: Int = 900,
    val vadThreshold: Float = 0.008f,
    val maxRecordingMinutes: Int = 5,
    // Tier-0 fast formatting
    val enableFormatter: Boolean = true,
    val formatProfile: String = "General",
    val stripFillers: Boolean = true,
    val normalizeFullwidthAscii: Boolean = true,
    val trimChatTrailingPeriod: Boolean = true,
    // AI formatting provider (Desktop parity)
    val aiProvider: String = "local-tier0",
    val aiBaseUrl: String = "",
    val aiApiKey: String = "",
    val aiModel: String = "",
    val aiCustomPrompt: String = "",
    // Output automation & external IME behavior
    val autoCopy: Boolean = false,
    val saveHistory: Boolean = true,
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
            micGain = prefs.getFloat(KEY_MIC_GAIN, defaults.micGain).coerceIn(0.5f, 4.0f),
            micSource = prefs.getString(KEY_MIC_SOURCE, defaults.micSource) ?: defaults.micSource,
            vadAutoCommit = prefs.getBoolean(KEY_VAD_AUTO_COMMIT, defaults.vadAutoCommit),
            vadSilenceMs = prefs.getInt(KEY_VAD_SILENCE_MS, defaults.vadSilenceMs),
            vadThreshold = prefs.getFloat(KEY_VAD_THRESHOLD, defaults.vadThreshold),
            maxRecordingMinutes = prefs.getInt(KEY_MAX_RECORDING_MIN, defaults.maxRecordingMinutes),
            enableFormatter = prefs.getBoolean(KEY_ENABLE_FORMATTER, defaults.enableFormatter),
            formatProfile = prefs.getString(KEY_FORMAT_PROFILE, defaults.formatProfile)
                ?: defaults.formatProfile,
            stripFillers = prefs.getBoolean(KEY_STRIP_FILLERS, defaults.stripFillers),
            normalizeFullwidthAscii = prefs.getBoolean(
                KEY_NORMALIZE_FULLWIDTH,
                defaults.normalizeFullwidthAscii,
            ),
            trimChatTrailingPeriod = prefs.getBoolean(
                KEY_TRIM_CHAT_PERIOD,
                defaults.trimChatTrailingPeriod,
            ),
            aiProvider = prefs.getString(KEY_AI_PROVIDER, defaults.aiProvider) ?: defaults.aiProvider,
            aiBaseUrl = prefs.getString(KEY_AI_BASE_URL, defaults.aiBaseUrl) ?: defaults.aiBaseUrl,
            aiApiKey = prefs.getString(KEY_AI_API_KEY, defaults.aiApiKey) ?: defaults.aiApiKey,
            aiModel = prefs.getString(KEY_AI_MODEL, defaults.aiModel) ?: defaults.aiModel,
            aiCustomPrompt = prefs.getString(KEY_AI_CUSTOM_PROMPT, defaults.aiCustomPrompt)
                ?: defaults.aiCustomPrompt,
            autoCopy = prefs.getBoolean(KEY_AUTO_COPY, defaults.autoCopy),
            saveHistory = prefs.getBoolean(KEY_SAVE_HISTORY, defaults.saveHistory),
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
            .putFloat(KEY_MIC_GAIN, settings.micGain.coerceIn(0.5f, 4.0f))
            .putString(KEY_MIC_SOURCE, settings.micSource)
            .putBoolean(KEY_VAD_AUTO_COMMIT, settings.vadAutoCommit)
            .putInt(KEY_VAD_SILENCE_MS, settings.vadSilenceMs)
            .putFloat(KEY_VAD_THRESHOLD, settings.vadThreshold)
            .putInt(KEY_MAX_RECORDING_MIN, settings.maxRecordingMinutes)
            .putBoolean(KEY_ENABLE_FORMATTER, settings.enableFormatter)
            .putString(KEY_FORMAT_PROFILE, settings.formatProfile)
            .putBoolean(KEY_STRIP_FILLERS, settings.stripFillers)
            .putBoolean(KEY_NORMALIZE_FULLWIDTH, settings.normalizeFullwidthAscii)
            .putBoolean(KEY_TRIM_CHAT_PERIOD, settings.trimChatTrailingPeriod)
            .putString(KEY_AI_PROVIDER, settings.aiProvider)
            .putString(KEY_AI_BASE_URL, settings.aiBaseUrl)
            .putString(KEY_AI_API_KEY, settings.aiApiKey)
            .putString(KEY_AI_MODEL, settings.aiModel)
            .putString(KEY_AI_CUSTOM_PROMPT, settings.aiCustomPrompt)
            .putBoolean(KEY_AUTO_COPY, settings.autoCopy)
            .putBoolean(KEY_SAVE_HISTORY, settings.saveHistory)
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
        private const val KEY_MIC_GAIN = "mic_gain"
        private const val KEY_MIC_SOURCE = "mic_source"
        private const val KEY_VAD_AUTO_COMMIT = "vad_auto_commit"
        private const val KEY_VAD_SILENCE_MS = "vad_silence_ms"
        private const val KEY_VAD_THRESHOLD = "vad_threshold"
        private const val KEY_MAX_RECORDING_MIN = "max_recording_minutes"
        private const val KEY_ENABLE_FORMATTER = "enable_formatter"
        private const val KEY_FORMAT_PROFILE = "format_profile"
        private const val KEY_STRIP_FILLERS = "strip_fillers"
        private const val KEY_NORMALIZE_FULLWIDTH = "normalize_fullwidth_ascii"
        private const val KEY_TRIM_CHAT_PERIOD = "trim_chat_trailing_period"
        private const val KEY_AI_PROVIDER = "ai_provider"
        private const val KEY_AI_BASE_URL = "ai_base_url"
        private const val KEY_AI_API_KEY = "ai_api_key"
        private const val KEY_AI_MODEL = "ai_model"
        private const val KEY_AI_CUSTOM_PROMPT = "ai_custom_prompt"
        private const val KEY_AUTO_COPY = "auto_copy"
        private const val KEY_SAVE_HISTORY = "save_history"
        private const val KEY_ENABLE_HAPTICS = "enable_haptics"
        private const val KEY_AUTO_START_ON_IME_OPEN = "auto_start_on_ime_open"
        private const val KEY_AUTO_RETURN_TO_PREVIOUS_IME = "auto_return_to_previous_ime"
        private const val KEY_LEXICON_JSON = "lexicon_json"

        fun encodeEngineConfigJson(settings: OhvSettings): String {
            // When VAD auto-commit is disabled, set a very large silence timeout so the user
            // finishes utterances manually instead of auto-committing mid-thought.
            val effectiveSilenceMs = if (settings.vadAutoCommit) {
                settings.vadSilenceMs.coerceIn(150, 15_000)
            } else {
                600_000
            }
            return JSONObject()
                .put("vad_silence_ms", effectiveSilenceMs)
                .put("vad_threshold", settings.vadThreshold.toDouble())
                .put("enable_fast_format", settings.enableFormatter)
                .put("format_profile", settings.formatProfile)
                .put("strip_fillers", settings.stripFillers)
                .put("normalize_fullwidth_ascii", settings.normalizeFullwidthAscii)
                .put("trim_chat_trailing_period", settings.trimChatTrailingPeriod)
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
                        .put("surface", surface),
                )
            }
            return array.toString()
        }
    }
}
