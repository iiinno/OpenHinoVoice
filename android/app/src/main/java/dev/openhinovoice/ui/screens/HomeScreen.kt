package dev.openhinovoice.ui.screens

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Book
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentCopy
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Keyboard
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.openhinovoice.audio.VoiceAudioRecorder
import dev.openhinovoice.data.AiFormatterClient
import dev.openhinovoice.data.HistoryEntry
import dev.openhinovoice.data.LexiconEntry
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.data.OhvSettings
import dev.openhinovoice.ffi.OhvEngineClient
import dev.openhinovoice.model.HaasModelManager
import dev.openhinovoice.model.ModelState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.log10

private enum class HomeVoicePhase {
    Idle,
    LoadingModel,
    Listening,
    Finalizing,
    AiFormatting,
}

@OptIn(ExperimentalCoroutinesApi::class)
@Composable
fun HomeScreen(
    settings: OhvSettings,
    lexicon: List<LexiconEntry>,
    history: List<HistoryEntry>,
    hasMicPermission: Boolean,
    modelManager: HaasModelManager,
    modelState: ModelState,
    resumeTick: Int,
    onRequestMicPermission: () -> Unit,
    onRecordHistory: (HistoryEntry) -> Unit,
    onOpenModelHub: () -> Unit,
    onOpenAiFormat: () -> Unit,
    onOpenLexicon: () -> Unit,
    onOpenHistory: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val engineDispatcher = remember { Dispatchers.IO.limitedParallelism(1) }
    val audioRecorder = remember(context) { VoiceAudioRecorder(context.applicationContext) }

    val isImeEnabled = remember(resumeTick) {
        runCatching {
            val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
            imm?.enabledInputMethodList?.any { it.packageName == context.packageName } == true
        }.getOrDefault(false)
    }
    val isModelReady = modelState is ModelState.Ready

    var engineClient by remember { mutableStateOf<OhvEngineClient?>(null) }
    var phase by remember { mutableStateOf(HomeVoicePhase.Idle) }
    var liveRms by remember { mutableFloatStateOf(0f) }
    var speechDetected by remember { mutableStateOf(false) }
    var partialText by remember { mutableStateOf("") }
    var lastText by remember { mutableStateOf(history.firstOrNull()?.text.orEmpty()) }
    var lastRawText by remember { mutableStateOf(history.firstOrNull()?.rawText.orEmpty()) }
    var lastElapsedMs by remember { mutableLongStateOf(history.firstOrNull()?.elapsedMs ?: 0L) }
    var lastUsedAi by remember { mutableStateOf(history.firstOrNull()?.usedAi == true) }
    var showRawText by remember { mutableStateOf(false) }
    var copiedFeedback by remember { mutableStateOf(false) }
    var statusBanner by remember { mutableStateOf<String?>(null) }

    val waveformBars = remember {
        mutableStateListOf<Float>().apply { repeat(20) { add(0.08f) } }
    }

    val isListeningRef = remember { AtomicBoolean(false) }
    val isCancelledRef = remember { AtomicBoolean(false) }
    val vadCommittedRef = remember { AtomicBoolean(false) }
    var frameChannel by remember { mutableStateOf<Channel<Pair<ShortArray, Float>>?>(null) }
    var consumerJob by remember { mutableStateOf<Job?>(null) }
    var activeJob by remember { mutableStateOf<Job?>(null) }

    DisposableEffect(Unit) {
        onDispose {
            isCancelledRef.set(true)
            isListeningRef.set(false)
            audioRecorder.stop()
            frameChannel?.close()
            consumerJob?.cancel()
            activeJob?.cancel()
            runCatching { engineClient?.close() }
            engineClient = null
        }
    }

    fun copyToClipboard(text: String) {
        if (text.isBlank()) return
        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        cm?.setPrimaryClip(ClipData.newPlainText("OpenHinoVoice", text))
        copiedFeedback = true
    }

    fun pushWaveformLevel(rms: Float) {
        val normalized = (rms * 5.0f).coerceIn(0.08f, 1f)
        if (waveformBars.isNotEmpty()) {
            waveformBars.removeAt(0)
            waveformBars.add(normalized)
        }
    }

    fun resetWaveform() {
        for (i in waveformBars.indices) {
            waveformBars[i] = 0.08f
        }
    }

    suspend fun finalizeWithAiAndRecord(committed: String, raw: String, asrMs: Long) {
        if (committed.isBlank()) {
            phase = HomeVoicePhase.Idle
            partialText = ""
            return
        }
        var finalText = committed
        var totalMs = asrMs
        var usedAi = false
        if (settings.aiProvider != "local-tier0") {
            phase = HomeVoicePhase.AiFormatting
            val aiOutcome = AiFormatterClient.formatIfEnabled(settings, committed)
            finalText = aiOutcome.text
            totalMs += aiOutcome.elapsedMs
            usedAi = aiOutcome.usedAi
            if (aiOutcome.warning != null) {
                statusBanner = aiOutcome.warning
            }
        }
        lastText = finalText
        lastRawText = raw.ifBlank { committed }
        lastElapsedMs = totalMs
        lastUsedAi = usedAi
        showRawText = false
        copiedFeedback = false
        partialText = ""
        phase = HomeVoicePhase.Idle

        if (settings.autoCopy) {
            copyToClipboard(finalText)
        }
        if (settings.saveHistory) {
            onRecordHistory(
                HistoryEntry(
                    text = finalText,
                    rawText = lastRawText,
                    elapsedMs = totalMs,
                    source = "アプリ",
                    usedAi = usedAi,
                ),
            )
        }
    }

    fun cancelListening() {
        isCancelledRef.set(true)
        isListeningRef.set(false)
        audioRecorder.stop()
        frameChannel?.close()
        frameChannel = null
        consumerJob?.cancel()
        consumerJob = null
        activeJob?.cancel()
        liveRms = 0f
        speechDetected = false
        partialText = ""
        resetWaveform()
        phase = HomeVoicePhase.Idle
        engineClient?.let { client ->
            scope.launch(engineDispatcher) { runCatching { client.cancelSession() } }
        }
    }

    fun finishListeningManually() {
        if (!isListeningRef.compareAndSet(true, false)) return
        audioRecorder.stop()
        frameChannel?.close()
        phase = HomeVoicePhase.Finalizing
        liveRms = 0f
        speechDetected = false
        resetWaveform()

        val client = engineClient ?: run {
            phase = HomeVoicePhase.Idle
            return
        }

        activeJob = scope.launch {
            consumerJob?.join()
            if (vadCommittedRef.get() || isCancelledRef.get()) return@launch

            val t0 = System.nanoTime()
            val finish = withContext(engineDispatcher) {
                runCatching { client.finishSession() }.getOrNull()
            }
            val elapsedMs = finish?.elapsedMs?.takeIf { it > 0L }
                ?: ((System.nanoTime() - t0) / 1_000_000L)

            if (finish == null || !finish.error.isNullOrBlank()) {
                statusBanner = finish?.error ?: "音声の確定に失敗しました"
                phase = HomeVoicePhase.Idle
                return@launch
            }
            finalizeWithAiAndRecord(finish.committedText, finish.rawText, elapsedMs)
        }
    }

    fun startListening() {
        if (!hasMicPermission) {
            onRequestMicPermission()
            return
        }
        val modelFile = modelManager.modelFileOrNull()
        if (modelFile == null) {
            onOpenModelHub()
            return
        }

        statusBanner = null
        copiedFeedback = false
        isCancelledRef.set(false)
        vadCommittedRef.set(false)
        partialText = ""
        resetWaveform()

        activeJob?.cancel()
        activeJob = scope.launch {
            val configJson = OhvPreferences.encodeEngineConfigJson(settings)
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
                phase = HomeVoicePhase.LoadingModel
                val res = withContext(engineDispatcher) {
                    runCatching { client.loadModel(modelFile.absolutePath) }.getOrNull()
                }
                if (res == null || !res.ok) {
                    statusBanner = res?.error ?: "モデルの読み込みに失敗しました"
                    phase = HomeVoicePhase.Idle
                    return@launch
                }
            }

            val started = withContext(engineDispatcher) {
                runCatching { client.startSession() }.getOrDefault(false)
            }
            if (!started) {
                statusBanner = "音声認識セッションを開始できませんでした"
                phase = HomeVoicePhase.Idle
                return@launch
            }

            isListeningRef.set(true)
            phase = HomeVoicePhase.Listening

            val channel = Channel<Pair<ShortArray, Float>>(
                capacity = 64,
                onBufferOverflow = BufferOverflow.DROP_OLDEST,
            )
            frameChannel = channel
            consumerJob = scope.launch(engineDispatcher) {
                for ((samples, frameRms) in channel) {
                    if (isCancelledRef.get()) break
                    val t0 = System.nanoTime()
                    val result = runCatching { client.pushPcm16(samples) }.getOrNull() ?: continue
                    val pushMs = (System.nanoTime() - t0) / 1_000_000L

                    if (result.vadCommitted) {
                        vadCommittedRef.set(true)
                        if (isListeningRef.compareAndSet(true, false)) {
                            audioRecorder.stop()
                            channel.close()
                        }
                        withContext(Dispatchers.Main.immediate) {
                            if (isCancelledRef.get()) return@withContext
                            liveRms = 0f
                            speechDetected = false
                            resetWaveform()
                            finalizeWithAiAndRecord(result.committedText, result.rawText, pushMs)
                        }
                        break
                    } else if (isListeningRef.get()) {
                        withContext(Dispatchers.Main.immediate) {
                            if (!isListeningRef.get()) return@withContext
                            val effRms = (if (result.rms > 0f) result.rms else frameRms).coerceIn(0f, 1f)
                            liveRms = effRms
                            speechDetected = result.speechActive
                            pushWaveformLevel(effRms)
                            if (result.partialText.isNotEmpty()) {
                                partialText = result.partialText
                            }
                        }
                    }
                }
            }

            audioRecorder.start(
                scope = scope,
                onFrame = { pcm, rms ->
                    if (isListeningRef.get()) {
                        channel.trySend(pcm to rms)
                    }
                },
                onError = { msg ->
                    isListeningRef.set(false)
                    isCancelledRef.set(true)
                    audioRecorder.stop()
                    channel.close()
                    scope.launch(Dispatchers.Main.immediate) {
                        statusBanner = msg
                        phase = HomeVoicePhase.Idle
                    }
                },
            )
        }
    }

    val rmsDb = if (liveRms > 1e-5f) (20.0 * log10(liveRms.toDouble())).toInt() else -60
    val heroTitle = when (phase) {
        HomeVoicePhase.Idle -> "待機中"
        HomeVoicePhase.LoadingModel -> "モデルを読み込み中…"
        HomeVoicePhase.Listening -> if (speechDetected) "音声を検出中" else "発話を待機中"
        HomeVoicePhase.Finalizing -> "文字起こしを確定中…"
        HomeVoicePhase.AiFormatting -> "AI 整形中…"
    }
    val aiSummary = when (settings.aiProvider) {
        "openai-compat" -> settings.aiModel.ifBlank { "OpenAI 互換（未設定）" }
        "anthropic" -> settings.aiModel.ifBlank { "Anthropic 互換（未設定）" }
        else -> "ルール整形（${profileLabel(settings.formatProfile)}）"
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 18.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Text(
                text = "OpenHinoVoice",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = "完全オフライン音声入力 · デスクトップ同等エンジン搭載",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // Compact Setup Banner (only shown when something is missing)
        if (!hasMicPermission || !isModelReady || !isImeEnabled) {
            Surface(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(22.dp),
                color = MaterialTheme.colorScheme.secondaryContainer,
            ) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSecondaryContainer,
                        )
                        Text(
                            text = "初期セットアップを完了してください",
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.onSecondaryContainer,
                        )
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                    ) {
                        if (!hasMicPermission) {
                            FilledTonalButton(
                                onClick = onRequestMicPermission,
                                modifier = Modifier.weight(1f),
                            ) { Text("マイク許可") }
                        }
                        if (!isModelReady) {
                            FilledTonalButton(
                                onClick = onOpenModelHub,
                                modifier = Modifier.weight(1f),
                            ) { Text("モデル取得") }
                        }
                        if (!isImeEnabled) {
                            FilledTonalButton(
                                onClick = {
                                    runCatching {
                                        context.startActivity(
                                            Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
                                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                            },
                                        )
                                    }
                                },
                                modifier = Modifier.weight(1f),
                            ) { Text("IME 有効化") }
                        }
                    }
                }
            }
        }

        // Desktop-Parity Expressive Hero Voice Card
        ElevatedCard(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(28.dp),
            colors = CardDefaults.elevatedCardColors(
                containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
            ),
        ) {
            Column(
                modifier = Modifier.padding(20.dp),
                verticalArrangement = Arrangement.spacedBy(16.dp),
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = heroTitle,
                            style = MaterialTheme.typography.titleLarge,
                            fontWeight = FontWeight.Bold,
                        )
                        Text(
                            text = if (phase == HomeVoicePhase.Listening) {
                                "$rmsDb dB · ストリーミング中"
                            } else {
                                "ここで音声入力をすぐテストできます"
                            },
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        if (phase == HomeVoicePhase.Listening) {
                            OutlinedButton(
                                onClick = ::cancelListening,
                                shape = RoundedCornerShape(999.dp),
                            ) {
                                Icon(Icons.Rounded.Close, contentDescription = "キャンセル", modifier = Modifier.size(18.dp))
                            }
                        }
                        val isListening = phase == HomeVoicePhase.Listening
                        val isBusy = phase == HomeVoicePhase.LoadingModel ||
                            phase == HomeVoicePhase.Finalizing ||
                            phase == HomeVoicePhase.AiFormatting
                        val pillRadius by animateDpAsState(
                            targetValue = if (isListening) 16.dp else 999.dp,
                            animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
                            label = "hero_fab_morph",
                        )
                        Button(
                            onClick = {
                                if (isListening) finishListeningManually() else startListening()
                            },
                            enabled = !isBusy,
                            shape = RoundedCornerShape(pillRadius),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = if (isListening) {
                                    MaterialTheme.colorScheme.error
                                } else {
                                    MaterialTheme.colorScheme.primary
                                },
                            ),
                        ) {
                            Icon(
                                imageVector = if (isListening) Icons.Rounded.Stop else Icons.Rounded.Mic,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp),
                            )
                            Spacer(Modifier.size(6.dp))
                            Text(
                                text = when {
                                    isBusy -> "処理中"
                                    isListening -> "確定"
                                    else -> "録音開始"
                                },
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }

                // Live 20-bar Waveform
                Surface(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(62.dp),
                    shape = RoundedCornerShape(18.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerLowest,
                    border = BorderStroke(
                        width = 1.dp,
                        color = if (phase == HomeVoicePhase.Listening) {
                            MaterialTheme.colorScheme.primary.copy(alpha = 0.45f)
                        } else {
                            MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)
                        },
                    ),
                ) {
                    Row(
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(horizontal = 14.dp, vertical = 10.dp),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.Bottom,
                    ) {
                        waveformBars.forEach { level ->
                            val barColor by animateColorAsState(
                                targetValue = when {
                                    phase == HomeVoicePhase.Listening && speechDetected ->
                                        MaterialTheme.colorScheme.primary
                                    phase == HomeVoicePhase.Listening ->
                                        MaterialTheme.colorScheme.tertiary
                                    else ->
                                        MaterialTheme.colorScheme.outlineVariant
                                },
                                label = "wave_color",
                            )
                            val h = (4f + level.coerceIn(0.08f, 1f) * 36f).dp
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(h)
                                    .clip(RoundedCornerShape(999.dp))
                                    .background(barColor),
                            )
                        }
                    }
                }

                // Live Streaming Partial Text
                if (partialText.isNotEmpty()) {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.45f),
                    ) {
                        Text(
                            text = partialText,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                        )
                    }
                }

                statusBanner?.let { msg ->
                    Text(
                        text = msg,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
            }
        }

        // Latest Result Card (Desktop Parity)
        if (lastText.isNotEmpty()) {
            OutlinedCard(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(24.dp),
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                text = "直前の結果",
                                style = MaterialTheme.typography.labelLarge,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            if (lastElapsedMs > 0L) {
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.secondaryContainer,
                                ) {
                                    Text(
                                        text = "${lastElapsedMs} ms",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSecondaryContainer,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                    )
                                }
                            }
                            if (lastUsedAi) {
                                Surface(
                                    shape = RoundedCornerShape(999.dp),
                                    color = MaterialTheme.colorScheme.tertiaryContainer,
                                ) {
                                    Text(
                                        text = "AI整形",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onTertiaryContainer,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                                    )
                                }
                            }
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            if (lastRawText.isNotBlank() && lastRawText != lastText) {
                                TextButton(onClick = { showRawText = !showRawText }) {
                                    Text(if (showRawText) "整形後" else "原文")
                                }
                            }
                            FilledTonalButton(
                                onClick = { copyToClipboard(if (showRawText) lastRawText else lastText) },
                            ) {
                                Icon(
                                    imageVector = if (copiedFeedback) Icons.Rounded.Check else Icons.Rounded.ContentCopy,
                                    contentDescription = null,
                                    modifier = Modifier.size(16.dp),
                                )
                                Spacer(Modifier.size(4.dp))
                                Text(if (copiedFeedback) "コピー済" else "コピー")
                            }
                        }
                    }

                    Text(
                        text = if (showRawText) lastRawText else lastText,
                        style = MaterialTheme.typography.bodyLarge,
                    )
                }
            }
        }

        // Desktop-Parity 2x2 Quick Status Tiles
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                StatusTile(
                    modifier = Modifier.weight(1f),
                    icon = Icons.Rounded.Memory,
                    label = "音声認識モデル",
                    value = if (isModelReady) "Haas-ja-v1.0" else "未取得（タップ）",
                    active = isModelReady,
                    onClick = onOpenModelHub,
                )
                StatusTile(
                    modifier = Modifier.weight(1f),
                    icon = Icons.Rounded.AutoFixHigh,
                    label = "文章整形",
                    value = aiSummary,
                    active = settings.enableFormatter || settings.aiProvider != "local-tier0",
                    onClick = onOpenAiFormat,
                )
            }
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                StatusTile(
                    modifier = Modifier.weight(1f),
                    icon = Icons.Rounded.Book,
                    label = "ユーザー辞書",
                    value = "${lexicon.size} 件登録",
                    active = lexicon.isNotEmpty(),
                    onClick = onOpenLexicon,
                )
                StatusTile(
                    modifier = Modifier.weight(1f),
                    icon = Icons.Rounded.History,
                    label = "入力履歴",
                    value = "${history.size} 件保存",
                    active = history.isNotEmpty(),
                    onClick = onOpenHistory,
                )
            }
        }

        // Quick Keyboard Picker Action
        OutlinedCard(
            modifier = Modifier
                .fillMaxWidth()
                .clickable {
                    val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager
                    imm?.showInputMethodPicker()
                },
            shape = RoundedCornerShape(20.dp),
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 16.dp, vertical = 14.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Icon(
                    imageVector = Icons.Rounded.Keyboard,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                )
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = "外付け音声キーボード切替",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        text = if (isImeEnabled) {
                            "有効化済み · Gboard 等から地球儀ボタンで切替可能"
                        } else {
                            "タップしてキーボード切替ピッカーを開く"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Spacer(Modifier.height(8.dp))
    }
}

@Composable
private fun StatusTile(
    modifier: Modifier = Modifier,
    icon: ImageVector,
    label: String,
    value: String,
    active: Boolean,
    onClick: () -> Unit,
) {
    Surface(
        modifier = modifier
            .clip(RoundedCornerShape(20.dp))
            .clickable(onClick = onClick),
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        border = BorderStroke(
            width = 1.dp,
            color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f),
        ),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(8.dp)
                        .clip(CircleShape)
                        .background(
                            if (active) MaterialTheme.colorScheme.primary
                            else MaterialTheme.colorScheme.outline,
                        ),
                )
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.onSurfaceVariant,
                    modifier = Modifier.size(16.dp),
                )
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
            Text(
                text = value,
                style = MaterialTheme.typography.bodyMedium,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
            )
        }
    }
}

private fun profileLabel(profile: String): String = when (profile) {
    "Chat" -> "チャット"
    "Code" -> "コード"
    "Email" -> "メール"
    else -> "標準"
}
