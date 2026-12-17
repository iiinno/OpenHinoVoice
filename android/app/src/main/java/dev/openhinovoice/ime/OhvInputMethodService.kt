package dev.openhinovoice.ime

import android.Manifest
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputMethodManager
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.platform.ComposeView
import androidx.compose.ui.platform.ViewCompositionStrategy
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.lifecycle.setViewTreeLifecycleOwner
import androidx.lifecycle.setViewTreeViewModelStoreOwner
import androidx.savedstate.SavedStateRegistry
import androidx.savedstate.SavedStateRegistryController
import androidx.savedstate.SavedStateRegistryOwner
import androidx.savedstate.setViewTreeSavedStateRegistryOwner
import dev.openhinovoice.MainActivity
import dev.openhinovoice.audio.SoundCue
import dev.openhinovoice.audio.SoundCuePlayer
import dev.openhinovoice.audio.VoiceAudioRecorder
import dev.openhinovoice.data.AiFormatterClient
import dev.openhinovoice.data.HistoryEntry
import dev.openhinovoice.data.OhvHistoryStore
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.ffi.OhvEngineClient
import dev.openhinovoice.ffi.OhvSharedEngine
import dev.openhinovoice.model.HaasModelManager
import dev.openhinovoice.ui.theme.OhvM3eTheme
import dev.openhinovoice.ui.theme.ThemePreference
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean

enum class VoiceImePhase {
    Idle,
    LoadingModel,
    Listening,
    Finalizing,
    Error,
}

data class VoiceImeUiState(
    val phase: VoiceImePhase = VoiceImePhase.Idle,
    val themePreference: ThemePreference = ThemePreference.SYSTEM,
    val isCompactStyle: Boolean = false,
    val partialText: String = "",
    val lastCommittedPreview: String = "",
    val statusMessage: String? = null,
    val warningMessage: String? = null,
    val isVoiceEditTarget: Boolean = false,
    val rms: Float = 0f,
    val speechActive: Boolean = false,
    val hasRecordAudioPermission: Boolean = true,
    val isModelAvailable: Boolean = true,
    val canUndo: Boolean = false,
    val canSwapToRawTranscript: Boolean = false,
)

@OptIn(ExperimentalCoroutinesApi::class)
class OhvInputMethodService :
    InputMethodService(),
    LifecycleOwner,
    ViewModelStoreOwner,
    SavedStateRegistryOwner {

    private val lifecycleRegistry = LifecycleRegistry(this)
    private val store = ViewModelStore()
    private val savedStateRegistryController = SavedStateRegistryController.create(this)

    override val lifecycle: Lifecycle get() = lifecycleRegistry
    override val viewModelStore: ViewModelStore get() = store
    override val savedStateRegistry: SavedStateRegistry
        get() = savedStateRegistryController.savedStateRegistry

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private val engineDispatcher = Dispatchers.IO.limitedParallelism(1)

    private lateinit var preferences: OhvPreferences
    private lateinit var historyStore: OhvHistoryStore
    private lateinit var modelManager: HaasModelManager
    private lateinit var audioRecorder: VoiceAudioRecorder

    private var engineClient: OhvEngineClient? = null
    private var composeView: ComposeView? = null
    private var activeToggleJob: Job? = null
    private var prewarmJob: Job? = null
    private var audioConsumerJob: Job? = null
    private var audioFrameChannel: Channel<Pair<ShortArray, Float>>? = null

    private val isListeningActive = AtomicBoolean(false)
    private val isSessionCancelled = AtomicBoolean(false)
    private val vadAlreadyCommitted = AtomicBoolean(false)
    private var lastDisplayedPartial: String = ""
    private var hapticsEnabled: Boolean = true
    private var lastCommittedText: String = ""
    private var lastRawText: String = ""

    private val _uiState = MutableStateFlow(VoiceImeUiState())
    val uiState: StateFlow<VoiceImeUiState> = _uiState.asStateFlow()

    override fun onCreate() {
        super.onCreate()
        savedStateRegistryController.performRestore(null)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)

        preferences = OhvPreferences(applicationContext)
        historyStore = OhvHistoryStore(applicationContext)
        modelManager = HaasModelManager(applicationContext)
        audioRecorder = VoiceAudioRecorder(applicationContext)

        refreshEnvironmentState()

        serviceScope.launch {
            audioRecorder.rmsFlow.collect { rms ->
                if (isListeningActive.get()) {
                    _uiState.update { it.copy(rms = rms.coerceIn(0f, 1f)) }
                }
            }
        }
    }

    override fun onCreateInputView(): View {
        attachViewTreeOwners(window?.window?.decorView)

        val view = ComposeView(this).apply {
            attachViewTreeOwners(this)
            setViewCompositionStrategy(ViewCompositionStrategy.DisposeOnViewTreeLifecycleDestroyed)
            setContent {
                val state by uiState.collectAsState()
                OhvM3eTheme(themePreference = state.themePreference) {
                    VoiceImeStrip(
                        state = state,
                        onMicToggle = ::handleMicToggle,
                        onUndoClick = ::handleUndoLastCommit,
                        onSwapToRawClick = ::handleSwapToRawTranscript,
                        onClearOrCancelClick = ::handleClearOrCancel,
                        onBackspaceClick = ::handleBackspace,
                        onEnterClick = ::handleEnterAction,
                        onSwitchKeyboardClick = ::handleSwitchKeyboard,
                        onOpenSettingsClick = ::handleOpenCompanionSettings,
                    )
                }
            }
        }
        composeView = view
        return view
    }

    override fun onStartInputView(editorInfo: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(editorInfo, restarting)
        attachViewTreeOwners(window?.window?.decorView)
        refreshEnvironmentState()

        if (lifecycleRegistry.currentState == Lifecycle.State.CREATED) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        }
        if (lifecycleRegistry.currentState == Lifecycle.State.STARTED) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
        }

        val settings = preferences.loadSettings()
        val snapshot = _uiState.value
        if (settings.autoStartOnImeOpen &&
            !restarting &&
            snapshot.hasRecordAudioPermission &&
            snapshot.isModelAvailable &&
            !isListeningActive.get() &&
            snapshot.phase == VoiceImePhase.Idle
        ) {
            startVoiceSession(triggerHaptics = false)
        } else if (snapshot.isModelAvailable) {
            prewarmEngineAsync()
        }
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        stopAndCancelIfActive()
        OhvSharedEngine.scheduleIdleUnload(preferences.loadSettings().keepModelMinutes)

        if (lifecycleRegistry.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        serviceScope.launch(engineDispatcher) {
            OhvSharedEngine.trimMemory(level)
        }
    }

    override fun onDestroy() {
        stopAndCancelIfActive()
        serviceScope.cancel()
        engineClient = null

        if (lifecycleRegistry.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
        }
        if (lifecycleRegistry.currentState.isAtLeast(Lifecycle.State.STARTED)) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        }
        if (lifecycleRegistry.currentState != Lifecycle.State.DESTROYED) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
        }
        store.clear()
        composeView = null
        super.onDestroy()
    }

    private fun attachViewTreeOwners(view: View?) {
        view ?: return
        view.setViewTreeLifecycleOwner(this)
        view.setViewTreeViewModelStoreOwner(this)
        view.setViewTreeSavedStateRegistryOwner(this)
    }

    private fun mapThemePreference(themeMode: String): ThemePreference =
        when (themeMode.lowercase()) {
            "light" -> ThemePreference.LIGHT
            "dark" -> ThemePreference.DARK
            else -> ThemePreference.SYSTEM
        }

    private fun refreshEnvironmentState() {
        val hasPermission = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        val modelReady = modelManager.modelFileOrNull() != null
        val settings = preferences.loadSettings()
        hapticsEnabled = settings.enableHaptics
        val selectedText = runCatching {
            currentInputConnection?.getSelectedText(0)?.toString()?.trim().orEmpty()
        }.getOrDefault("")
        val isVoiceEdit = settings.editMode &&
            settings.aiProvider != "local-tier0" &&
            selectedText.isNotEmpty()

        _uiState.update { current ->
            current.copy(
                themePreference = mapThemePreference(settings.themeMode),
                isCompactStyle = settings.imeStripStyle == "compact",
                isVoiceEditTarget = isVoiceEdit,
                hasRecordAudioPermission = hasPermission,
                isModelAvailable = modelReady,
            )
        }

        val lexicon = preferences.loadLexicon()
        serviceScope.launch(engineDispatcher) {
            OhvSharedEngine.updateIfAlive(settings, lexicon)
        }
    }

    private fun prewarmEngineAsync() {
        if (prewarmJob?.isActive == true) return
        val modelFile = modelManager.modelFileOrNull() ?: return
        val settings = preferences.loadSettings()
        val lexicon = preferences.loadLexicon()

        prewarmJob = serviceScope.launch(engineDispatcher) {
            val client = OhvSharedEngine.acquire(settings, lexicon).also { engineClient = it }
            if (!client.isModelLoaded()) {
                runCatching { client.loadModel(modelFile.absolutePath) }
            }
        }
    }

    private fun handleMicToggle() {
        when (_uiState.value.phase) {
            VoiceImePhase.Idle, VoiceImePhase.Error -> startVoiceSession(triggerHaptics = true)
            VoiceImePhase.Listening -> finishVoiceSessionManually()
            VoiceImePhase.LoadingModel, VoiceImePhase.Finalizing -> Unit
        }
    }

    private fun startVoiceSession(triggerHaptics: Boolean = true) {
        refreshEnvironmentState()
        val snapshot = _uiState.value
        val modelFile = modelManager.modelFileOrNull()
        if (!snapshot.hasRecordAudioPermission || modelFile == null) {
            _uiState.update {
                it.copy(
                    hasRecordAudioPermission = snapshot.hasRecordAudioPermission,
                    isModelAvailable = modelFile != null,
                )
            }
            return
        }

        if (triggerHaptics) {
            triggerHapticFeedback()
        }
        activeToggleJob?.cancel()
        audioFrameChannel?.close()
        audioConsumerJob?.cancel()
        isSessionCancelled.set(false)
        vadAlreadyCommitted.set(false)
        lastDisplayedPartial = ""

        activeToggleJob = serviceScope.launch {
            val settings = preferences.loadSettings()
            val lexicon = preferences.loadLexicon()
            val selectedTextForEdit = if (settings.editMode && settings.aiProvider != "local-tier0") {
                runCatching { currentInputConnection?.getSelectedText(0)?.toString()?.trim() }
                    .getOrNull()
                    ?.takeIf { it.isNotEmpty() }
            } else {
                null
            }

            val client = withContext(engineDispatcher) {
                OhvSharedEngine.acquire(settings, lexicon).also { engineClient = it }
            }

            val loaded = withContext(engineDispatcher) { client.isModelLoaded() }
            if (!loaded) {
                _uiState.update {
                    it.copy(
                        phase = VoiceImePhase.LoadingModel,
                        statusMessage = "モデルを読み込み中…",
                    )
                }
                val loadResult = withContext(engineDispatcher) {
                    runCatching { client.loadModel(modelFile.absolutePath) }
                }
                val modelLoad = loadResult.getOrNull()
                if (loadResult.isFailure || modelLoad == null || !modelLoad.ok) {
                    _uiState.update {
                        it.copy(
                            phase = VoiceImePhase.Error,
                            statusMessage = modelLoad?.error?.takeIf { msg -> msg.isNotBlank() }
                                ?: "モデルの読み込みに失敗しました",
                        )
                    }
                    return@launch
                }
            }

            val startResult = withContext(engineDispatcher) {
                runCatching { client.startSession() }
            }
            if (startResult.isFailure) {
                _uiState.update {
                    it.copy(
                        phase = VoiceImePhase.Error,
                        statusMessage = "音声認識を開始できませんでした",
                    )
                }
                return@launch
            }

            isListeningActive.set(true)
            SoundCuePlayer.play(settings, SoundCue.RecordingStart)
            _uiState.update {
                it.copy(
                    phase = VoiceImePhase.Listening,
                    partialText = "",
                    statusMessage = null,
                    warningMessage = null,
                    isVoiceEditTarget = selectedTextForEdit != null,
                    rms = 0f,
                    speechActive = false,
                )
            }

            val channel = Channel<Pair<ShortArray, Float>>(
                capacity = AUDIO_CHANNEL_CAPACITY,
                onBufferOverflow = BufferOverflow.DROP_OLDEST,
            )
            audioFrameChannel = channel
            audioConsumerJob = serviceScope.launch(engineDispatcher) {
                for ((samples, frameRms) in channel) {
                    if (isSessionCancelled.get()) break
                    val result = runCatching { client.pushPcm16(samples) }.getOrNull() ?: continue

                    if (result.vadCommitted) {
                        vadAlreadyCommitted.set(true)
                        if (isListeningActive.compareAndSet(true, false)) {
                            audioRecorder.stop()
                            channel.close()
                        }
                        withContext(Dispatchers.Main.immediate) {
                            if (isSessionCancelled.get()) return@withContext
                            val finalizeSettings = preferences.loadSettings()
                            var finalCommitted = result.committedText
                            var usedAi = false
                            val asrMs = result.elapsedMs
                            var aiMs = 0L
                            var warningMsg: String? = null
                            if (finalCommitted.isNotBlank() && finalizeSettings.aiProvider != "local-tier0") {
                                _uiState.update {
                                    it.copy(
                                        phase = VoiceImePhase.Finalizing,
                                        partialText = finalCommitted,
                                        statusMessage = if (selectedTextForEdit != null) "AI 音声編集中…" else "AI 整形中…",
                                        rms = 0f,
                                        speechActive = false,
                                    )
                                }
                                val aiOutcome = AiFormatterClient.formatIfEnabled(
                                    settings = finalizeSettings,
                                    input = finalCommitted,
                                    selectedText = selectedTextForEdit,
                                )
                                finalCommitted = aiOutcome.text
                                usedAi = aiOutcome.usedAi
                                aiMs = aiOutcome.elapsedMs
                                warningMsg = aiOutcome.warning
                            }
                            commitRecognizedText(
                                committedText = finalCommitted,
                                rawText = result.rawText,
                                elapsedMs = asrMs + aiMs,
                                asrMs = asrMs,
                                aiMs = aiMs,
                                usedAi = usedAi,
                            )
                            triggerHapticFeedback()
                            SoundCuePlayer.play(finalizeSettings, SoundCue.Commit)
                            _uiState.update {
                                it.copy(
                                    phase = VoiceImePhase.Idle,
                                    partialText = "",
                                    rms = 0f,
                                    speechActive = false,
                                    statusMessage = null,
                                    warningMessage = warningMsg,
                                    isVoiceEditTarget = false,
                                )
                            }
                            maybeAutoReturnToPreviousIme(finalCommitted)
                        }
                        break
                    } else if (isListeningActive.get()) {
                        withContext(Dispatchers.Main.immediate) {
                            if (!isListeningActive.get()) return@withContext
                            // Keep live partial text exclusively inside the IME preview panel
                            // instead of mutating the target app's text field via setComposingText.
                            if (result.partialText.isNotEmpty() &&
                                result.partialText != lastDisplayedPartial
                            ) {
                                lastDisplayedPartial = result.partialText
                            }
                            val effectiveRms = (if (result.rms > 0f) result.rms else frameRms)
                                .coerceIn(0f, 1f)
                            _uiState.update {
                                it.copy(
                                    partialText = if (result.partialText.isNotEmpty()) {
                                        result.partialText
                                    } else {
                                        it.partialText
                                    },
                                    rms = effectiveRms,
                                    speechActive = result.speechActive,
                                )
                            }
                        }
                    }
                }
            }

            audioRecorder.start(
                scope = serviceScope,
                micGain = settings.micGain,
                micSource = settings.micSource,
                onFrame = { pcm16Frame, frameRms ->
                    if (isListeningActive.get()) {
                        channel.trySend(pcm16Frame to frameRms)
                    }
                },
                onError = { errorMessage ->
                    isListeningActive.set(false)
                    isSessionCancelled.set(true)
                    audioRecorder.stop()
                    channel.close()
                    serviceScope.launch(Dispatchers.Main.immediate) {
                        lastDisplayedPartial = ""
                        currentInputConnection?.finishComposingText()
                        _uiState.update {
                            it.copy(
                                phase = VoiceImePhase.Error,
                                partialText = "",
                                rms = 0f,
                                speechActive = false,
                                statusMessage = errorMessage.ifBlank { "マイク入力エラーが発生しました" },
                            )
                        }
                    }
                },
            )
        }
    }

    private fun finishVoiceSessionManually() {
        if (!isListeningActive.compareAndSet(true, false)) return
        audioRecorder.stop()
        audioFrameChannel?.close()
        triggerHapticFeedback()

        _uiState.update {
            it.copy(
                phase = VoiceImePhase.Finalizing,
                rms = 0f,
                speechActive = false,
            )
        }

        val client = engineClient
        if (client == null) {
            lastDisplayedPartial = ""
            currentInputConnection?.finishComposingText()
            _uiState.update { it.copy(phase = VoiceImePhase.Idle, partialText = "") }
            return
        }

        activeToggleJob = serviceScope.launch {
            audioConsumerJob?.join()
            if (vadAlreadyCommitted.get() || isSessionCancelled.get()) {
                return@launch
            }

            val finish = withContext(engineDispatcher) {
                runCatching { client.finishSession() }.getOrNull()
            }

            if (finish == null || !finish.error.isNullOrBlank()) {
                lastDisplayedPartial = ""
                currentInputConnection?.finishComposingText()
                _uiState.update {
                    it.copy(
                        phase = VoiceImePhase.Error,
                        partialText = "",
                        statusMessage = finish?.error ?: "音声の確定に失敗しました",
                    )
                }
                return@launch
            }

            val finalizeSettings = preferences.loadSettings()
            val selectedTextForEdit = if (finalizeSettings.editMode && finalizeSettings.aiProvider != "local-tier0") {
                runCatching { currentInputConnection?.getSelectedText(0)?.toString()?.trim() }
                    .getOrNull()
                    ?.takeIf { it.isNotEmpty() }
            } else {
                null
            }
            var finalCommitted = finish.committedText
            var usedAi = false
            val asrMs = finish.elapsedMs
            var aiMs = 0L
            var warningMsg: String? = null
            if (finalCommitted.isNotBlank() && finalizeSettings.aiProvider != "local-tier0") {
                _uiState.update {
                    it.copy(
                        partialText = finalCommitted,
                        statusMessage = if (selectedTextForEdit != null) "AI 音声編集中…" else "AI 整形中…",
                    )
                }
                val aiOutcome = AiFormatterClient.formatIfEnabled(
                    settings = finalizeSettings,
                    input = finalCommitted,
                    selectedText = selectedTextForEdit,
                )
                finalCommitted = aiOutcome.text
                usedAi = aiOutcome.usedAi
                aiMs = aiOutcome.elapsedMs
                warningMsg = aiOutcome.warning
            }

            commitRecognizedText(
                committedText = finalCommitted,
                rawText = finish.rawText,
                elapsedMs = asrMs + aiMs,
                asrMs = asrMs,
                aiMs = aiMs,
                usedAi = usedAi,
            )
            SoundCuePlayer.play(finalizeSettings, SoundCue.Commit)
            _uiState.update {
                it.copy(
                    phase = VoiceImePhase.Idle,
                    partialText = "",
                    statusMessage = null,
                    warningMessage = warningMsg,
                    isVoiceEditTarget = false,
                )
            }
            maybeAutoReturnToPreviousIme(finalCommitted)
        }
    }

    private fun commitRecognizedText(
        committedText: String,
        rawText: String,
        elapsedMs: Long = 0L,
        asrMs: Long = 0L,
        aiMs: Long = 0L,
        usedAi: Boolean = false,
    ) {
        lastDisplayedPartial = ""
        val ic = currentInputConnection
        if (committedText.isEmpty()) {
            return
        }

        ic?.commitText(committedText, 1)
        lastCommittedText = committedText
        lastRawText = rawText.ifBlank { committedText }

        val currentSettings = preferences.loadSettings()
        if (currentSettings.autoCopy) {
            runCatching {
                val cm = getSystemService(CLIPBOARD_SERVICE) as? ClipboardManager
                cm?.setPrimaryClip(ClipData.newPlainText("OpenHinoVoice", committedText))
            }
        }
        if (currentSettings.saveHistory) {
            runCatching {
                historyStore.append(
                    HistoryEntry(
                        text = committedText,
                        rawText = lastRawText,
                        elapsedMs = elapsedMs,
                        asrMs = asrMs,
                        aiMs = aiMs,
                        source = "IME",
                        usedAi = usedAi,
                    ),
                )
            }
        }

        _uiState.update {
            it.copy(
                lastCommittedPreview = committedText,
                canUndo = lastCommittedText.isNotEmpty(),
                canSwapToRawTranscript = lastRawText.isNotEmpty() && lastRawText != lastCommittedText,
            )
        }
    }

    private fun maybeAutoReturnToPreviousIme(committedText: String) {
        if (committedText.isBlank()) return
        if (!preferences.loadSettings().autoReturnToPreviousIme) return
        returnToPreviousIme()
    }

    private fun returnToPreviousIme(): Boolean {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            if (runCatching { switchToPreviousInputMethod() }.getOrDefault(false)) {
                return true
            }
        }
        return runCatching { switchToNextInputMethod(false) }.getOrDefault(false)
    }

    private fun stopAndCancelIfActive() {
        isSessionCancelled.set(true)
        val wasActive = isListeningActive.getAndSet(false)
        activeToggleJob?.cancel()
        audioRecorder.stop()
        audioFrameChannel?.close()
        audioFrameChannel = null
        audioConsumerJob?.cancel()
        audioConsumerJob = null
        lastDisplayedPartial = ""

        if (wasActive || _uiState.value.phase == VoiceImePhase.Listening || _uiState.value.phase == VoiceImePhase.Finalizing) {
            currentInputConnection?.setComposingText("", 1)
            currentInputConnection?.finishComposingText()
            val client = engineClient
            if (client != null) {
                serviceScope.launch(engineDispatcher) {
                    runCatching { client.cancelSession() }
                }
            }
        }

        _uiState.update {
            it.copy(
                phase = VoiceImePhase.Idle,
                partialText = "",
                rms = 0f,
                speechActive = false,
            )
        }
    }

    private fun handleUndoLastCommit() {
        if (lastCommittedText.isEmpty()) return
        currentInputConnection?.deleteSurroundingText(lastCommittedText.length, 0)
        lastCommittedText = ""
        lastRawText = ""
        triggerHapticFeedback()
        _uiState.update {
            it.copy(
                canUndo = false,
                canSwapToRawTranscript = false,
            )
        }
    }

    private fun handleSwapToRawTranscript() {
        if (lastCommittedText.isEmpty() || lastRawText.isEmpty() || lastRawText == lastCommittedText) {
            return
        }
        currentInputConnection?.let { ic ->
            ic.beginBatchEdit()
            ic.deleteSurroundingText(lastCommittedText.length, 0)
            ic.commitText(lastRawText, 1)
            ic.endBatchEdit()
        }
        lastCommittedText = lastRawText
        triggerHapticFeedback()
        _uiState.update {
            it.copy(
                canUndo = lastCommittedText.isNotEmpty(),
                canSwapToRawTranscript = false,
            )
        }
    }

    private fun handleClearOrCancel() {
        triggerHapticFeedback()
        if (_uiState.value.phase != VoiceImePhase.Idle) {
            stopAndCancelIfActive()
            return
        }
        currentInputConnection?.setComposingText("", 1)
        currentInputConnection?.finishComposingText()
        lastCommittedText = ""
        lastRawText = ""
        _uiState.update {
            it.copy(
                partialText = "",
                lastCommittedPreview = "",
                statusMessage = null,
                canUndo = false,
                canSwapToRawTranscript = false,
            )
        }
    }

    private fun handleBackspace() {
        triggerHapticFeedback()
        sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
    }

    private fun handleEnterAction() {
        triggerHapticFeedback()
        val handled = sendDefaultEditorAction(true)
        if (!handled) {
            sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
        }
    }

    private fun handleSwitchKeyboard() {
        triggerHapticFeedback()
        val switched = returnToPreviousIme()
        if (!switched) {
            val imm = getSystemService(INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.showInputMethodPicker()
        }
    }

    private fun handleOpenCompanionSettings() {
        triggerHapticFeedback()
        val intent = Intent(this, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP)
        }
        startActivity(intent)
    }

    private fun triggerHapticFeedback() {
        if (!hapticsEnabled) return
        val performed = composeView?.performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY) == true
        if (performed) return

        runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val manager = getSystemService(VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                manager?.defaultVibrator?.vibrate(
                    VibrationEffect.createPredefined(VibrationEffect.EFFECT_CLICK),
                )
            } else {
                @Suppress("DEPRECATION")
                val vibrator = getSystemService(VIBRATOR_SERVICE) as? Vibrator
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    vibrator?.vibrate(
                        VibrationEffect.createOneShot(14L, VibrationEffect.DEFAULT_AMPLITUDE),
                    )
                }
            }
        }
    }

    companion object {
        private const val AUDIO_CHANNEL_CAPACITY = 64
    }
}
