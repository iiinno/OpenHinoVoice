package dev.openhinovoice.ui.screens

import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.KeyboardVoice
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Palette
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.openhinovoice.audio.SoundCuePlayer
import dev.openhinovoice.data.OhvSettings
import dev.openhinovoice.model.ModelState
import dev.openhinovoice.ui.theme.OhvMonoTelemetryStyle
import kotlin.math.roundToInt

private const val NOISE_GATE_MIN_RMS = 0.0005f
private const val NOISE_GATE_MAX_RMS = 0.030f
private const val SPEECH_RATIO_MIN = 1.05f
private const val SPEECH_RATIO_MAX = 4.0f

private fun rmsToNoiseGatePct(rms: Float): Int {
    val clamped = rms.coerceIn(NOISE_GATE_MIN_RMS, NOISE_GATE_MAX_RMS)
    return (((clamped - NOISE_GATE_MIN_RMS) / (NOISE_GATE_MAX_RMS - NOISE_GATE_MIN_RMS)) * 100f)
        .roundToInt()
        .coerceIn(0, 100)
}

private fun noiseGatePctToRms(pct: Int): Float {
    val p = pct.coerceIn(0, 100) / 100f
    val raw = NOISE_GATE_MIN_RMS + p * (NOISE_GATE_MAX_RMS - NOISE_GATE_MIN_RMS)
    return (raw * 10000f).roundToInt() / 10000f
}

private fun speechRatioToSensitivityPct(ratio: Float): Int {
    val clamped = ratio.coerceIn(SPEECH_RATIO_MIN, SPEECH_RATIO_MAX)
    return (((SPEECH_RATIO_MAX - clamped) / (SPEECH_RATIO_MAX - SPEECH_RATIO_MIN)) * 100f)
        .roundToInt()
        .coerceIn(0, 100)
}

private fun sensitivityPctToSpeechRatio(pct: Int): Float {
    val p = pct.coerceIn(0, 100) / 100f
    val raw = SPEECH_RATIO_MAX - p * (SPEECH_RATIO_MAX - SPEECH_RATIO_MIN)
    return (raw * 100f).roundToInt() / 100f
}

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SettingsScreen(
    settings: OhvSettings,
    modelState: ModelState,
    onUpdateSettings: (OhvSettings) -> Unit,
    onOpenModelHub: () -> Unit,
    onOpenSetupGuide: () -> Unit = {},
) {
    val context = LocalContext.current
    val themeOptions = listOf(
        "system" to "システム",
        "light" to "ライト",
        "dark" to "ダーク",
    )
    val imeStyleOptions = listOf(
        "standard" to "標準",
        "compact" to "コンパクト",
    )
    val soundSetOptions = listOf(
        "classic" to "クラシック",
        "soft" to "ソフト",
        "minimal" to "ミニマル",
        "rich" to "リッチ",
    )
    val maxMinuteChoices = listOf(1, 3, 5, 10, 30, 60)
    val keepModelChoices = listOf(0 to "常駐", 1 to "1分", 3 to "3分", 5 to "5分", 10 to "10分")
    val threadChoices = listOf(2 to "2", 4 to "4 (標準)", 6 to "6")
    val noiseGatePct = rmsToNoiseGatePct(settings.vadThreshold)
    val sensitivityPct = speechRatioToSensitivityPct(settings.vadSpeechRatio)

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 18.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
            Text(
                text = "設定",
                style = MaterialTheme.typography.headlineMedium,
                color = MaterialTheme.colorScheme.onSurface,
            )
            Text(
                text = "外観・VAD 音声検出・外付け IME 連携・出力の自動化を調整",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // 外観・表示（デスクトップ版 Display 相当）
        SettingsSectionCard(
            title = "外観・表示",
            icon = Icons.Rounded.Palette,
        ) {
            Text(
                text = "テーマ（デスクトップ版と同一パレット）",
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                themeOptions.forEachIndexed { index, (modeValue, label) ->
                    SegmentedButton(
                        selected = settings.themeMode == modeValue,
                        onClick = { onUpdateSettings(settings.copy(themeMode = modeValue)) },
                        shape = SegmentedButtonDefaults.itemShape(
                            index = index,
                            count = themeOptions.size,
                        ),
                    ) {
                        Text(label, maxLines = 1)
                    }
                }
            }

            SettingsToggleRow(
                title = "リアルタイム文字起こしプレビュー",
                subtitle = "発話中に途中経過をプレビュー表示（OFF で省電力）",
                checked = settings.enablePartialCaption,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(enablePartialCaption = enabled))
                },
            )

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "IME バーの高さ",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Medium,
                )
                SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                    imeStyleOptions.forEachIndexed { index, (styleValue, label) ->
                        SegmentedButton(
                            selected = settings.imeStripStyle == styleValue,
                            onClick = { onUpdateSettings(settings.copy(imeStripStyle = styleValue)) },
                            shape = SegmentedButtonDefaults.itemShape(
                                index = index,
                                count = imeStyleOptions.size,
                            ),
                        ) {
                            Text(label, maxLines = 1)
                        }
                    }
                }
            }
        }

        // モデル管理
        SettingsSectionCard(
            title = "音声認識モデル",
            icon = Icons.Rounded.Memory,
            headerAction = if (modelState is ModelState.Ready) {
                {
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.tertiaryContainer,
                    ) {
                        Text(
                            text = "準備完了",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onTertiaryContainer,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
                        )
                    }
                }
            } else {
                null
            },
        ) {
            Text(
                text = when (modelState) {
                    is ModelState.Ready -> "Haas-ja-v1.0-Ternary インストール済み（${modelState.sizeBytes / (1024 * 1024)} MB）"
                    is ModelState.Downloading -> "ダウンロード中… ${(modelState.progress * 100).roundToInt()}%"
                    is ModelState.Verifying -> "整合性を検証中…"
                    is ModelState.Error -> "エラー: ${modelState.message}"
                    ModelState.NotDownloaded -> "未ダウンロード"
                },
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            FilledTonalButton(
                onClick = onOpenModelHub,
                shape = CircleShape,
                modifier = Modifier
                    .fillMaxWidth()
                    .height(46.dp),
            ) {
                Text("モデル管理を開く")
            }

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "アイドル時のモデル自動解放",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Medium,
                )
                Text(
                    text = "常駐にすると即応、分指定でメモリを自動解放",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    keepModelChoices.forEach { (mins, label) ->
                        FilterChip(
                            selected = settings.keepModelMinutes == mins,
                            onClick = { onUpdateSettings(settings.copy(keepModelMinutes = mins)) },
                            shape = CircleShape,
                            label = { Text(label) },
                        )
                    }
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "推論スレッド数",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Medium,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    threadChoices.forEach { (threads, label) ->
                        FilterChip(
                            selected = settings.numThreads == threads,
                            onClick = { onUpdateSettings(settings.copy(numThreads = threads)) },
                            shape = CircleShape,
                            label = { Text(label) },
                        )
                    }
                }
            }
        }

        // 外付け音声入力（既存 IME 連携）
        SettingsSectionCard(
            title = "外付け音声入力（既存 IME 連携）",
            icon = Icons.Rounded.KeyboardVoice,
        ) {
            SettingsToggleRow(
                title = "切替時にすぐ録音開始",
                subtitle = "Gboard 等のキーボードから切り替えた瞬間に自動で録音を開始",
                checked = settings.autoStartOnImeOpen,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(autoStartOnImeOpen = enabled))
                },
            )

            SettingsToggleRow(
                title = "確定後に元のキーボードへ戻る",
                subtitle = "音声入力の確定後、自動的に元の IME へ切り替え",
                checked = settings.autoReturnToPreviousIme,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(autoReturnToPreviousIme = enabled))
                },
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                OutlinedButton(
                    onClick = {
                        runCatching {
                            context.startActivity(
                                Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
                                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                },
                            )
                        }
                    },
                    shape = CircleShape,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(44.dp),
                ) {
                    Text("キーボード設定", maxLines = 1)
                }
                FilledTonalButton(
                    onClick = {
                        val launched = runCatching {
                            context.startActivity(
                                Intent(Settings.ACTION_VOICE_INPUT_SETTINGS).apply {
                                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                },
                            )
                        }.isSuccess
                        if (!launched) {
                            runCatching {
                                context.startActivity(
                                    Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
                                        addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                    },
                                )
                            }
                        }
                    },
                    shape = CircleShape,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                    modifier = Modifier
                        .weight(1f)
                        .height(44.dp),
                ) {
                    Text("OS 音声認識", maxLines = 1)
                }
            }

            TextButton(
                onClick = onOpenSetupGuide,
                modifier = Modifier.align(Alignment.End),
            ) {
                Text("初期セットアップガイドを開く")
            }
        }

        // 出力の自動化・フィードバック（効果音・触覚）
        SettingsSectionCard(
            title = "出力・サウンドフィードバック",
            icon = Icons.Rounded.Tune,
        ) {
            SettingsToggleRow(
                title = "自動コピー",
                subtitle = "認識結果をクリップボードへ自動コピー",
                checked = settings.autoCopy,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(autoCopy = enabled))
                },
            )

            SettingsToggleRow(
                title = "履歴に保存",
                subtitle = "IME・OS 音声入力・アプリ内テストの結果を履歴タブへ保存",
                checked = settings.saveHistory,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(saveHistory = enabled))
                },
            )

            SettingsToggleRow(
                title = "効果音（録音開始・確定・キャンセル）",
                subtitle = "デスクトップ版と同等のサウンドキューを再生",
                checked = settings.enableSounds,
                onCheckedChange = { enabled ->
                    val next = settings.copy(enableSounds = enabled)
                    onUpdateSettings(next)
                    if (enabled) {
                        SoundCuePlayer.playPreview(next.soundSet, next.soundVolume)
                    }
                },
            )

            if (settings.enableSounds) {
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Text(
                            text = "効果音の音量",
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                        )
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            TextButton(
                                onClick = {
                                    SoundCuePlayer.playPreview(settings.soundSet, settings.soundVolume)
                                },
                                contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp),
                            ) {
                                Text("テスト再生", maxLines = 1)
                            }
                            Surface(
                                shape = CircleShape,
                                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                            ) {
                                Text(
                                    text = "${settings.soundVolume}%",
                                    style = OhvMonoTelemetryStyle,
                                    color = MaterialTheme.colorScheme.primary,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                                )
                            }
                        }
                    }
                    Slider(
                        value = settings.soundVolume.toFloat(),
                        onValueChange = { raw ->
                            val snapped = ((raw / 5f).roundToInt() * 5).coerceIn(0, 100)
                            onUpdateSettings(settings.copy(soundVolume = snapped))
                        },
                        onValueChangeFinished = {
                            SoundCuePlayer.playPreview(settings.soundSet, settings.soundVolume)
                        },
                        valueRange = 0f..100f,
                    )
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        soundSetOptions.forEach { (id, label) ->
                            FilterChip(
                                selected = settings.soundSet == id,
                                onClick = {
                                    onUpdateSettings(settings.copy(soundSet = id))
                                    SoundCuePlayer.playPreview(id, settings.soundVolume)
                                },
                                shape = CircleShape,
                                label = { Text(label) },
                            )
                        }
                    }
                }
            }

            SettingsToggleRow(
                title = "触覚フィードバック",
                subtitle = "録音開始・確定・キー操作時のバイブレーション",
                checked = settings.enableHaptics,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(enableHaptics = enabled))
                },
            )
        }

        // マイク・音声検出（VAD）
        SettingsSectionCard(
            title = "マイク・音声検出（VAD）",
            icon = Icons.Rounded.Mic,
            headerAction = {
                TextButton(
                    onClick = {
                        val defaults = OhvSettings()
                        onUpdateSettings(
                            settings.copy(
                                micGain = defaults.micGain,
                                micSource = defaults.micSource,
                                vadAutoCommit = defaults.vadAutoCommit,
                                vadSilenceMs = defaults.vadSilenceMs,
                                vadThreshold = defaults.vadThreshold,
                                vadSpeechRatio = defaults.vadSpeechRatio,
                                vadPrerollMs = defaults.vadPrerollMs,
                                maxRecordingMinutes = defaults.maxRecordingMinutes,
                            ),
                        )
                    },
                ) {
                    Text("リセット")
                }
            },
        ) {
            // マイク感度（入力ゲイン）
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "マイク感度（入力ゲイン）",
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "声が小さい・精度が低い場合は高めに設定（ソフトリミッター付き）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            text = String.format(java.util.Locale.US, "%.1fx", settings.micGain),
                            style = OhvMonoTelemetryStyle,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }
                Slider(
                    value = settings.micGain.coerceIn(0.5f, 4.0f),
                    onValueChange = { raw ->
                        val snapped = ((raw * 10f).roundToInt() / 10f).coerceIn(0.5f, 4.0f)
                        onUpdateSettings(settings.copy(micGain = snapped))
                    },
                    valueRange = 0.5f..4.0f,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(1.0f to "1.0x", 1.8f to "1.8x (標準)", 2.5f to "2.5x", 3.5f to "3.5x").forEach { (gain, label) ->
                        FilterChip(
                            selected = kotlin.math.abs(settings.micGain - gain) < 0.05f,
                            onClick = { onUpdateSettings(settings.copy(micGain = gain)) },
                            shape = CircleShape,
                            label = { Text(label) },
                        )
                    }
                }
            }

            // マイク入力ソース
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "マイク入力ソース",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Medium,
                )
                val micSources = listOf(
                    "mic" to "標準マイク（AGC有）",
                    "voice_recognition" to "音声認識用（生音）",
                )
                SingleChoiceSegmentedButtonRow(modifier = Modifier.fillMaxWidth()) {
                    micSources.forEachIndexed { index, (value, label) ->
                        SegmentedButton(
                            selected = settings.micSource == value,
                            onClick = { onUpdateSettings(settings.copy(micSource = value)) },
                            shape = SegmentedButtonDefaults.itemShape(
                                index = index,
                                count = micSources.size,
                            ),
                        ) {
                            Text(label, maxLines = 1)
                        }
                    }
                }
            }

            SettingsToggleRow(
                title = "VAD 自動確定",
                subtitle = "話終わりの無音を検知して自動で確定",
                checked = settings.vadAutoCommit,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(vadAutoCommit = enabled))
                },
            )

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "検出感度（環境音適応 VAD）",
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "周囲のノイズ床に自動適応（高いほど小声でも検出）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            text = "$sensitivityPct%",
                            style = OhvMonoTelemetryStyle,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }
                Slider(
                    value = sensitivityPct.toFloat(),
                    onValueChange = { raw ->
                        val snapped = ((raw / 5f).roundToInt() * 5).coerceIn(0, 100)
                        onUpdateSettings(settings.copy(vadSpeechRatio = sensitivityPctToSpeechRatio(snapped)))
                    },
                    valueRange = 0f..100f,
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "ノイズゲート",
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "高いほど環境音を除外（低いほど小声に反応）",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            text = "$noiseGatePct%",
                            style = OhvMonoTelemetryStyle,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }
                Slider(
                    value = noiseGatePct.toFloat(),
                    onValueChange = { raw ->
                        val snapped = ((raw / 5f).roundToInt() * 5).coerceIn(0, 100)
                        onUpdateSettings(settings.copy(vadThreshold = noiseGatePctToRms(snapped)))
                    },
                    valueRange = 0f..100f,
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "先読みバッファ（頭切れ防止）",
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "話し始め直前の音声を保持する時間",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            text = "${settings.vadPrerollMs} ms",
                            style = OhvMonoTelemetryStyle,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }
                Slider(
                    value = settings.vadPrerollMs.toFloat().coerceIn(0f, 600f),
                    onValueChange = { raw ->
                        val snapped = ((raw / 20f).roundToInt() * 20).coerceIn(0, 600)
                        onUpdateSettings(settings.copy(vadPrerollMs = snapped))
                    },
                    valueRange = 0f..600f,
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "無音確定までの待機",
                            style = MaterialTheme.typography.bodyLarge,
                            fontWeight = FontWeight.Medium,
                        )
                        Text(
                            text = "発話終了とみなす無音時間",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                    Surface(
                        shape = CircleShape,
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        val silenceLabel = if (settings.vadSilenceMs >= 1000) {
                            String.format(java.util.Locale.US, "%.1f 秒", settings.vadSilenceMs / 1000f)
                        } else {
                            "${settings.vadSilenceMs} ms"
                        }
                        Text(
                            text = silenceLabel,
                            style = OhvMonoTelemetryStyle,
                            color = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        )
                    }
                }
                Slider(
                    value = settings.vadSilenceMs.toFloat().coerceIn(150f, 10_000f),
                    onValueChange = { raw ->
                        val snapped = ((raw / 100f).roundToInt() * 100).coerceIn(150, 10_000)
                        onUpdateSettings(settings.copy(vadSilenceMs = snapped))
                    },
                    valueRange = 150f..10_000f,
                    enabled = settings.vadAutoCommit,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    listOf(900 to "0.9秒", 2000 to "2秒", 5000 to "5秒", 10_000 to "10秒").forEach { (ms, label) ->
                        FilterChip(
                            selected = settings.vadSilenceMs == ms,
                            onClick = { onUpdateSettings(settings.copy(vadSilenceMs = ms)) },
                            enabled = settings.vadAutoCommit,
                            shape = CircleShape,
                            label = { Text(label) },
                        )
                    }
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Text(
                    text = "最大録音時間",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Medium,
                )
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    maxMinuteChoices.forEach { mins ->
                        FilterChip(
                            selected = settings.maxRecordingMinutes == mins,
                            onClick = { onUpdateSettings(settings.copy(maxRecordingMinutes = mins)) },
                            shape = CircleShape,
                            label = { Text("${mins}分") },
                        )
                    }
                }
            }
        }

        // アプリ情報
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(24.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)),
        ) {
            Row(
                modifier = Modifier.padding(18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    modifier = Modifier.size(44.dp),
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Rounded.Info,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(22.dp),
                        )
                    }
                }
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "OpenHinoVoice Android Beta 1.0.0-beta.1",
                        style = MaterialTheme.typography.titleSmall,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                    Text(
                        text = "Rust + Haas-ja-v1.0-Ternary Streaming · M3E",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }

        Spacer(Modifier.height(6.dp))
    }
}

@Composable
private fun SettingsSectionCard(
    title: String,
    icon: ImageVector,
    headerAction: (@Composable () -> Unit)? = null,
    content: @Composable () -> Unit,
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)),
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        color = MaterialTheme.colorScheme.primaryContainer,
                        modifier = Modifier.size(36.dp),
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = icon,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.size(19.dp),
                            )
                        }
                    }
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
                    )
                }
                headerAction?.invoke()
            }
            content()
        }
    }
}

@Composable
private fun SettingsToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Column(modifier = Modifier.weight(1f)) {
            Text(
                text = title,
                style = MaterialTheme.typography.bodyLarge,
                fontWeight = FontWeight.Medium,
            )
            Text(
                text = subtitle,
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
        )
    }
}
