package dev.openhinovoice.data

import android.content.Context
import android.content.SharedPreferences
import org.json.JSONArray
import org.json.JSONObject
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

data class HistoryEntry(
    val id: String = UUID.randomUUID().toString(),
    val timestampMs: Long = System.currentTimeMillis(),
    val text: String,
    val rawText: String = text,
    val modelId: String = "Haas-ja-v1.0-Ternary",
    val elapsedMs: Long = 0L,
    val asrMs: Long = 0L,
    val aiMs: Long = 0L,
    val source: String = "IME",
    val usedAi: Boolean = false,
) {
    fun formattedTime(): String {
        val fmt = SimpleDateFormat("MM/dd HH:mm", Locale.JAPAN)
        return fmt.format(Date(timestampMs))
    }
}

class OhvHistoryStore(context: Context) {

    private val prefs: SharedPreferences =
        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun loadAll(): List<HistoryEntry> {
        val raw = prefs.getString(KEY_HISTORY_JSON, null) ?: return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            buildList(arr.length()) {
                for (i in 0 until arr.length()) {
                    val obj = arr.optJSONObject(i) ?: continue
                    val text = obj.optString("text", "")
                    if (text.isBlank()) continue
                    add(
                        HistoryEntry(
                            id = obj.optString("id", UUID.randomUUID().toString()),
                            timestampMs = obj.optLong("timestamp_ms", 0L),
                            text = text,
                            rawText = obj.optString("raw_text", text),
                            modelId = obj.optString("model_id", "Haas-ja-v1.0-Ternary"),
                            elapsedMs = obj.optLong("elapsed_ms", 0L),
                            asrMs = obj.optLong("asr_ms", 0L),
                            aiMs = obj.optLong("ai_ms", 0L),
                            source = obj.optString("source", "IME"),
                            usedAi = obj.optBoolean("used_ai", false),
                        ),
                    )
                }
            }
        }.getOrDefault(emptyList())
    }

    fun append(entry: HistoryEntry): List<HistoryEntry> {
        if (entry.text.isBlank()) return loadAll()
        val updated = (listOf(entry) + loadAll()).take(MAX_ENTRIES)
        saveAll(updated)
        return updated
    }

    fun deleteById(id: String): List<HistoryEntry> {
        val updated = loadAll().filterNot { it.id == id }
        saveAll(updated)
        return updated
    }

    fun clearAll() {
        prefs.edit().remove(KEY_HISTORY_JSON).apply()
    }

    private fun saveAll(entries: List<HistoryEntry>) {
        val arr = JSONArray()
        for (entry in entries) {
            arr.put(
                JSONObject()
                    .put("id", entry.id)
                    .put("timestamp_ms", entry.timestampMs)
                    .put("text", entry.text)
                    .put("raw_text", entry.rawText)
                    .put("model_id", entry.modelId)
                    .put("elapsed_ms", entry.elapsedMs)
                    .put("asr_ms", entry.asrMs)
                    .put("ai_ms", entry.aiMs)
                    .put("source", entry.source)
                    .put("used_ai", entry.usedAi),
            )
        }
        prefs.edit().putString(KEY_HISTORY_JSON, arr.toString()).apply()
    }

    companion object {
        private const val PREFS_NAME = "ohv_history_store"
        private const val KEY_HISTORY_JSON = "history_entries_json"
        private const val MAX_ENTRIES = 200

        fun exportAsPlainText(entries: List<HistoryEntry>): String =
            entries.joinToString("\n\n") { entry ->
                "[${entry.formattedTime()} / ${entry.source}${if (entry.usedAi) " / AI整形" else ""}]\n${entry.text}"
            }
    }
}
