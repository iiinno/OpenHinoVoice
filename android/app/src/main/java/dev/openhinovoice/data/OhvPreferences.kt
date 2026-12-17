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
    // Voice & Adaptive VAD (Desktop HybridVadGate parity)
    val micGain: Float = 1.8f,
    val micSource: String = "mic",
    val vadAutoCommit: Boolean = true,
    val vadSilenceMs: Int = 900,
    val vadThreshold: Float = 0.005f,
    val vadSpeechRatio: Float = 1.8f,
    val vadPrerollMs: Int = 240,
    val maxRecordingMinutes: Int = 5,
    // Display, Preview & Feedback (Desktop parity)
    val enablePartialCaption: Boolean = true,
    val imeStripStyle: String = "standard",
    val enableSounds: Boolean = true,
    val soundVolume: Int = 70,
    val soundSet: String = "classic",
    val enableHaptics: Boolean = true,
    // Runtime & Engine (Desktop parity)
    val keepModelMinutes: Int = 0,
    val numThreads: Int = 4,
    // Tier-0 fast formatting
    val enableFormatter: Boolean = true,
    val formatProfile: String = "General",
    val stripFillers: Boolean = true,
    val normalizeFullwidthAscii: Boolean = true,
    val trimChatTrailingPeriod: Boolean = true,
    // AI formatting & Voice Edit (Desktop parity)
    val aiProvider: String = "local-tier0",
    val aiBaseUrl: String = "",
    val aiApiKey: String = "",
    val aiModel: String = "",
    val aiChatGptModel: String = ChatGptAuthClient.DEFAULT_MODEL,
    val aiCustomPrompt: String = "",
    val aiFast: Boolean = false,
    val editMode: Boolean = true,
    // Output automation & external IME behavior
    val autoCopy: Boolean = false,
    val saveHistory: Boolean = true,
    val autoStartOnImeOpen: Boolean = true,
    val autoReturnToPreviousIme: Boolean = true,
    // Onboarding
    val setupCompleted: Boolean = false,
)

class OhvPreferences(context: Context) {

    init {
        ChatGptAuthClient.init(context)
    }

    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadSettings(): OhvSettings {
        val defaults = OhvSettings()
        return OhvSettings(
            themeMode = prefs.getString(KEY_THEME_MODE, defaults.themeMode) ?: defaults.themeMode,
            micGain = prefs.getFloat(KEY_MIC_GAIN, defaults.micGain).coerceIn(0.5f, 4.0f),
            micSource = prefs.getString(KEY_MIC_SOURCE, defaults.micSource) ?: defaults.micSource,
            vadAutoCommit = prefs.getBoolean(KEY_VAD_AUTO_COMMIT, defaults.vadAutoCommit),
            vadSilenceMs = prefs.getInt(KEY_VAD_SILENCE_MS, defaults.vadSilenceMs).coerceIn(150, 15_000),
            vadThreshold = prefs.getFloat(KEY_VAD_THRESHOLD, defaults.vadThreshold).coerceIn(0.0005f, 0.05f),
            vadSpeechRatio = prefs.getFloat(KEY_VAD_SPEECH_RATIO, defaults.vadSpeechRatio).coerceIn(1.05f, 4.0f),
            vadPrerollMs = prefs.getInt(KEY_VAD_PREROLL_MS, defaults.vadPrerollMs).coerceIn(0, 600),
            maxRecordingMinutes = prefs.getInt(KEY_MAX_RECORDING_MIN, defaults.maxRecordingMinutes).coerceIn(1, 60),
            enablePartialCaption = prefs.getBoolean(KEY_ENABLE_PARTIAL_CAPTION, defaults.enablePartialCaption),
            imeStripStyle = prefs.getString(KEY_IME_STRIP_STYLE, defaults.imeStripStyle) ?: defaults.imeStripStyle,
            enableSounds = prefs.getBoolean(KEY_ENABLE_SOUNDS, defaults.enableSounds),
            soundVolume = prefs.getInt(KEY_SOUND_VOLUME, defaults.soundVolume).coerceIn(0, 100),
            soundSet = prefs.getString(KEY_SOUND_SET, defaults.soundSet) ?: defaults.soundSet,
            enableHaptics = prefs.getBoolean(KEY_ENABLE_HAPTICS, defaults.enableHaptics),
            keepModelMinutes = prefs.getInt(KEY_KEEP_MODEL_MIN, defaults.keepModelMinutes).coerceIn(0, 120),
            numThreads = prefs.getInt(KEY_NUM_THREADS, defaults.numThreads).coerceIn(1, 8),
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
            aiChatGptModel = prefs.getString(KEY_AI_CHATGPT_MODEL, defaults.aiChatGptModel)
                ?: defaults.aiChatGptModel,
            aiCustomPrompt = prefs.getString(KEY_AI_CUSTOM_PROMPT, defaults.aiCustomPrompt)
                ?: defaults.aiCustomPrompt,
            aiFast = prefs.getBoolean(KEY_AI_FAST, defaults.aiFast),
            editMode = prefs.getBoolean(KEY_EDIT_MODE, defaults.editMode),
            autoCopy = prefs.getBoolean(KEY_AUTO_COPY, defaults.autoCopy),
            saveHistory = prefs.getBoolean(KEY_SAVE_HISTORY, defaults.saveHistory),
            autoStartOnImeOpen = prefs.getBoolean(
                KEY_AUTO_START_ON_IME_OPEN,
                defaults.autoStartOnImeOpen,
            ),
            autoReturnToPreviousIme = prefs.getBoolean(
                KEY_AUTO_RETURN_TO_PREVIOUS_IME,
                defaults.autoReturnToPreviousIme,
            ),
            setupCompleted = prefs.getBoolean(KEY_SETUP_COMPLETED, defaults.setupCompleted),
        )
    }

    fun saveSettings(settings: OhvSettings) {
        prefs.edit()
            .putString(KEY_THEME_MODE, settings.themeMode)
            .putFloat(KEY_MIC_GAIN, settings.micGain.coerceIn(0.5f, 4.0f))
            .putString(KEY_MIC_SOURCE, settings.micSource)
            .putBoolean(KEY_VAD_AUTO_COMMIT, settings.vadAutoCommit)
            .putInt(KEY_VAD_SILENCE_MS, settings.vadSilenceMs.coerceIn(150, 15_000))
            .putFloat(KEY_VAD_THRESHOLD, settings.vadThreshold.coerceIn(0.0005f, 0.05f))
            .putFloat(KEY_VAD_SPEECH_RATIO, settings.vadSpeechRatio.coerceIn(1.05f, 4.0f))
            .putInt(KEY_VAD_PREROLL_MS, settings.vadPrerollMs.coerceIn(0, 600))
            .putInt(KEY_MAX_RECORDING_MIN, settings.maxRecordingMinutes.coerceIn(1, 60))
            .putBoolean(KEY_ENABLE_PARTIAL_CAPTION, settings.enablePartialCaption)
            .putString(KEY_IME_STRIP_STYLE, settings.imeStripStyle)
            .putBoolean(KEY_ENABLE_SOUNDS, settings.enableSounds)
            .putInt(KEY_SOUND_VOLUME, settings.soundVolume.coerceIn(0, 100))
            .putString(KEY_SOUND_SET, settings.soundSet)
            .putBoolean(KEY_ENABLE_HAPTICS, settings.enableHaptics)
            .putInt(KEY_KEEP_MODEL_MIN, settings.keepModelMinutes.coerceIn(0, 120))
            .putInt(KEY_NUM_THREADS, settings.numThreads.coerceIn(1, 8))
            .putBoolean(KEY_ENABLE_FORMATTER, settings.enableFormatter)
            .putString(KEY_FORMAT_PROFILE, settings.formatProfile)
            .putBoolean(KEY_STRIP_FILLERS, settings.stripFillers)
            .putBoolean(KEY_NORMALIZE_FULLWIDTH, settings.normalizeFullwidthAscii)
            .putBoolean(KEY_TRIM_CHAT_PERIOD, settings.trimChatTrailingPeriod)
            .putString(KEY_AI_PROVIDER, settings.aiProvider)
            .putString(KEY_AI_BASE_URL, settings.aiBaseUrl)
            .putString(KEY_AI_API_KEY, settings.aiApiKey)
            .putString(KEY_AI_MODEL, settings.aiModel)
            .putString(KEY_AI_CHATGPT_MODEL, settings.aiChatGptModel)
            .putString(KEY_AI_CUSTOM_PROMPT, settings.aiCustomPrompt)
            .putBoolean(KEY_AI_FAST, settings.aiFast)
            .putBoolean(KEY_EDIT_MODE, settings.editMode)
            .putBoolean(KEY_AUTO_COPY, settings.autoCopy)
            .putBoolean(KEY_SAVE_HISTORY, settings.saveHistory)
            .putBoolean(KEY_AUTO_START_ON_IME_OPEN, settings.autoStartOnImeOpen)
            .putBoolean(KEY_AUTO_RETURN_TO_PREVIOUS_IME, settings.autoReturnToPreviousIme)
            .putBoolean(KEY_SETUP_COMPLETED, settings.setupCompleted)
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
        private const val KEY_VAD_SPEECH_RATIO = "vad_speech_ratio"
        private const val KEY_VAD_PREROLL_MS = "vad_preroll_ms"
        private const val KEY_MAX_RECORDING_MIN = "max_recording_minutes"
        private const val KEY_ENABLE_PARTIAL_CAPTION = "enable_partial_caption"
        private const val KEY_IME_STRIP_STYLE = "ime_strip_style"
        private const val KEY_ENABLE_SOUNDS = "enable_sounds"
        private const val KEY_SOUND_VOLUME = "sound_volume"
        private const val KEY_SOUND_SET = "sound_set"
        private const val KEY_ENABLE_HAPTICS = "enable_haptics"
        private const val KEY_KEEP_MODEL_MIN = "keep_model_minutes"
        private const val KEY_NUM_THREADS = "num_threads"
        private const val KEY_ENABLE_FORMATTER = "enable_formatter"
        private const val KEY_FORMAT_PROFILE = "format_profile"
        private const val KEY_STRIP_FILLERS = "strip_fillers"
        private const val KEY_NORMALIZE_FULLWIDTH = "normalize_fullwidth_ascii"
        private const val KEY_TRIM_CHAT_PERIOD = "trim_chat_trailing_period"
        private const val KEY_AI_PROVIDER = "ai_provider"
        private const val KEY_AI_BASE_URL = "ai_base_url"
        private const val KEY_AI_API_KEY = "ai_api_key"
        private const val KEY_AI_MODEL = "ai_model"
        private const val KEY_AI_CHATGPT_MODEL = "ai_chatgpt_model"
        private const val KEY_AI_CUSTOM_PROMPT = "ai_custom_prompt"
        private const val KEY_AI_FAST = "ai_fast"
        private const val KEY_EDIT_MODE = "edit_mode"
        private const val KEY_AUTO_COPY = "auto_copy"
        private const val KEY_SAVE_HISTORY = "save_history"
        private const val KEY_AUTO_START_ON_IME_OPEN = "auto_start_on_ime_open"
        private const val KEY_AUTO_RETURN_TO_PREVIOUS_IME = "auto_return_to_previous_ime"
        private const val KEY_SETUP_COMPLETED = "setup_completed"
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
                .put("num_threads", settings.numThreads.coerceIn(1, 8))
                .put("vad_silence_ms", effectiveSilenceMs)
                .put("vad_threshold", settings.vadThreshold.coerceIn(0.0005f, 0.05f).toDouble())
                .put("vad_speech_ratio", settings.vadSpeechRatio.coerceIn(1.05f, 4.0f).toDouble())
                .put("vad_preroll_ms", settings.vadPrerollMs.coerceIn(0, 600))
                .put("max_recording_seconds", settings.maxRecordingMinutes.coerceIn(1, 60) * 60)
                .put("enable_partial_caption", settings.enablePartialCaption)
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
