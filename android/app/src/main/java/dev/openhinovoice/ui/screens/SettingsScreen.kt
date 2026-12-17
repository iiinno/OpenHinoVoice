package dev.openhinovoice.ui.screens

import android.content.Intent
import android.provider.Settings
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.KeyboardVoice
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Palette
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import dev.openhinovoice.data.OhvSettings
import java.util.Locale
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun SettingsScreen(
    settings: OhvSettings,
    onUpdateSettings: (OhvSettings) -> Unit,
) {
    val context = LocalContext.current
    val themeOptions = listOf(
        "system" to "システム",
        "light" to "ライト",
        "dark" to "ダーク",
    )

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(
                text = "設定",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = "外観・音声入力・テキスト整形の動作を調整できます。",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // 外観
        SettingsSectionCard(
            title = "外観",
            icon = Icons.Rounded.Palette,
        ) {
            Text(
                text = "テーマ",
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
                        Text(label)
                    }
                }
            }
        }

        // 音声入力
        SettingsSectionCard(
            title = "音声入力",
            icon = Icons.Rounded.Mic,
        ) {
            SettingsToggleRow(
                title = "VAD 自動確定",
                subtitle = "話終わりに自動で確定",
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
                    Text(
                        text = "無音待機時間",
                        style = MaterialTheme.typography.bodyLarge,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = "${settings.vadSilenceMs} ms",
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.primary,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
                Slider(
                    value = settings.vadSilenceMs.toFloat().coerceIn(500f, 2000f),
                    onValueChange = { raw ->
                        val snapped = ((raw / 50f).roundToInt() * 50).coerceIn(500, 2000)
                        onUpdateSettings(settings.copy(vadSilenceMs = snapped))
                    },
                    valueRange = 500f..2000f,
                    enabled = settings.vadAutoCommit,
                )
            }

            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text(
                        text = "音声検知感度",
                        style = MaterialTheme.typography.bodyLarge,
                        fontWeight = FontWeight.Medium,
                    )
                    Text(
                        text = String.format(Locale.US, "%.3f", settings.vadThreshold),
                        style = MaterialTheme.typography.labelLarge,
                        color = MaterialTheme.colorScheme.primary,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
                Slider(
                    value = settings.vadThreshold.coerceIn(0.005f, 0.060f),
                    onValueChange = { raw ->
                        val rounded = (raw * 1000f).roundToInt() / 1000f
                        onUpdateSettings(settings.copy(vadThreshold = rounded))
                    },
                    valueRange = 0.005f..0.060f,
                )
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

            FilledTonalButton(
                onClick = {
                    val launchedVoiceSettings = runCatching {
                        context.startActivity(
                            Intent(Settings.ACTION_VOICE_INPUT_SETTINGS).apply {
                                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                            },
                        )
                    }.isSuccess
                    if (!launchedVoiceSettings) {
                        runCatching {
                            context.startActivity(
                                Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
                                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                },
                            )
                        }
                    }
                },
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text("OS の音声入力プロバイダを設定")
            }
        }

        // テキスト整形・操作感
        SettingsSectionCard(
            title = "テキスト整形・操作感",
            icon = Icons.Rounded.Tune,
        ) {
            SettingsToggleRow(
                title = "自動整形",
                subtitle = "文字起こしデータに句読点・辞書置換を適用",
                checked = settings.enableFormatter,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(enableFormatter = enabled))
                },
            )

            SettingsToggleRow(
                title = "触覚フィードバック",
                subtitle = "タップ時のバイブレーション",
                checked = settings.enableHaptics,
                onCheckedChange = { enabled ->
                    onUpdateSettings(settings.copy(enableHaptics = enabled))
                },
            )
        }

        // アプリ情報
        Surface(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(24.dp),
            color = MaterialTheme.colorScheme.surfaceContainerLow,
        ) {
            Row(
                modifier = Modifier.padding(18.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                Surface(
                    shape = RoundedCornerShape(16.dp),
                    color = MaterialTheme.colorScheme.secondaryContainer,
                    modifier = Modifier.size(46.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Info,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.onSecondaryContainer,
                        modifier = Modifier.padding(10.dp),
                    )
                }
                Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                    Text(
                        text = "OpenHinoVoice Android Beta 1.0.0-beta.1",
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.Bold,
                    )
                    Text(
                        text = "Rust + Haas-ja-v1.0-Ternary",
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
private fun SettingsSectionCard(
    title: String,
    icon: ImageVector,
    content: @Composable () -> Unit,
) {
    ElevatedCard(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(24.dp),
        colors = CardDefaults.elevatedCardColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
        ),
    ) {
        Column(
            modifier = Modifier.padding(18.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = MaterialTheme.colorScheme.primary,
                    modifier = Modifier.size(22.dp),
                )
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold,
                )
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
