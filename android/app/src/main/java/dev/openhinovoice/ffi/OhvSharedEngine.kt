package dev.openhinovoice.ffi

import dev.openhinovoice.data.LexiconEntry
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.data.OhvSettings
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

/**
 * Process-wide shared ASR engine holder so HomeScreen, OhvInputMethodService,
 * and OhvRecognitionService share a single loaded Haas-ja-v1.0-Ternary instance
 * (~167 MB) instead of duplicating model weights in RAM, with Desktop-parity
 * idle auto-unload (`keepModelMinutes`).
 */
object OhvSharedEngine {
    private val lock = Any()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private var sharedClient: OhvEngineClient? = null
    private var idleUnloadJob: Job? = null

    fun acquire(settings: OhvSettings, lexicon: List<LexiconEntry>): OhvEngineClient {
        val configJson = OhvPreferences.encodeEngineConfigJson(settings)
        synchronized(lock) {
            idleUnloadJob?.cancel()
            idleUnloadJob = null
            val existing = sharedClient
            if (existing != null && existing.isAvailable) {
                existing.updateConfig(configJson)
                existing.updateLexicon(lexicon)
                return existing
            }
            return OhvEngineClient(configJson).also { created ->
                created.updateLexicon(lexicon)
                sharedClient = created
            }
        }
    }

    fun updateIfAlive(settings: OhvSettings, lexicon: List<LexiconEntry>) {
        val configJson = OhvPreferences.encodeEngineConfigJson(settings)
        synchronized(lock) {
            val client = sharedClient ?: return
            if (client.isAvailable) {
                client.updateConfig(configJson)
                client.updateLexicon(lexicon)
            }
        }
    }

    fun scheduleIdleUnload(keepModelMinutes: Int) {
        synchronized(lock) {
            idleUnloadJob?.cancel()
            idleUnloadJob = null
            if (keepModelMinutes <= 0) return
            val delayMs = keepModelMinutes.coerceIn(1, 120) * 60_000L
            idleUnloadJob = scope.launch {
                delay(delayMs)
                trimMemory(15)
            }
        }
    }

    fun cancelIdleUnload() {
        synchronized(lock) {
            idleUnloadJob?.cancel()
            idleUnloadJob = null
        }
    }

    fun trimMemory(level: Int) {
        val client = synchronized(lock) { sharedClient } ?: return
        runCatching { client.trimMemory(level) }
    }
}
