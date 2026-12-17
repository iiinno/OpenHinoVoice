package dev.openhinovoice.ui.screens

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.Button
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import dev.openhinovoice.data.AiConnectionTestResult
import dev.openhinovoice.data.AiFormatterClient
import dev.openhinovoice.data.AiModelOption
import dev.openhinovoice.data.OhvSettings
import kotlinx.coroutines.launch

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AiFormatScreen(
    settings: OhvSettings,
    onUpdateSettings: (OhvSettings) -> Unit,
) {
    val scope = rememberCoroutineScope()
    var showApiKey by remember { mutableStateOf(false) }
    var models by remember { mutableStateOf<List<AiModelOption>>(emptyList()) }
    var loadingModels by remember { mutableStateOf(false) }
    var modelsError by remember { mutableStateOf<String?>(null) }
    var testingConnection by remember { mutableStateOf(false) }
    var testResult by remember { mutableStateOf<AiConnectionTestResult?>(null) }

    val providers = listOf(
        "local-tier0" to "ルール整形（LLM なし）",
        "openai-compat" to "OpenAI 互換 API",
        "anthropic" to "Anthropic 互換 API",
    )

    val profiles = listOf(
        "General" to "標準",
        "Chat" to "チャット",
        "Code" to "コード",
        "Email" to "メール",
    )

    fun refreshModels(targetSettings: OhvSettings) {
        if (targetSettings.aiProvider == "local-tier0") return
        scope.launch {
            loadingModels = true
            modelsError = null
            val res = AiFormatterClient.fetchModels(targetSettings)
            res.fold(
                onSuccess = { list -> models = list },
                onFailure = { err -> modelsError = err.message ?: "モデル一覧の取得に失敗しました" },
            )
            loadingModels = false
        }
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
                text = "文章整形・AI 編集",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
            )
            Text(
                text = "オフライン高速ルール整形と、OpenAI / Anthropic 互換 LLM 後処理を設定できます。",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }

        // Provider Card (Desktop ai_edit.rs parity)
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
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.AutoFixHigh,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        text = "整形エンジン",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                }

                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    providers.forEach { (value, label) ->
                        FilterChip(
                            selected = settings.aiProvider == value,
                            onClick = {
                                val next = settings.copy(
                                    aiProvider = value,
                                    aiBaseUrl = if (value == "anthropic" && settings.aiBaseUrl.isBlank()) {
                                        "https://api.anthropic.com/v1"
                                    } else {
                                        settings.aiBaseUrl
                                    },
                                )
                                onUpdateSettings(next)
                                testResult = null
                                modelsError = null
                            },
                            label = { Text(label) },
                        )
                    }
                }

                if (settings.aiProvider == "local-tier0") {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHighest.copy(alpha = 0.55f),
                    ) {
                        Text(
                            text = "句読点・フィラー除去・辞書置換のみ（完全オフライン / < 0.1ms）。ローカル LLM サーバー（Ollama / llama-server）を使う場合は「OpenAI 互換 API」を選択してください。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(12.dp),
                        )
                    }
                } else {
                    OutlinedTextField(
                        value = settings.aiBaseUrl,
                        onValueChange = { onUpdateSettings(settings.copy(aiBaseUrl = it)) },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                        shape = RoundedCornerShape(14.dp),
                        label = { Text("Base URL") },
                        placeholder = {
                            Text(
                                if (settings.aiProvider == "anthropic") {
                                    "https://api.anthropic.com/v1"
                                } else {
                                    "https://api.openai.com/v1 または http://192.168.x.x:8080/v1"
                                },
                            )
                        },
                    )

                    OutlinedTextField(
                        value = settings.aiApiKey,
                        onValueChange = { onUpdateSettings(settings.copy(aiApiKey = it)) },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                        shape = RoundedCornerShape(14.dp),
                        label = { Text("API キー") },
                        placeholder = {
                            Text(
                                if (settings.aiProvider == "anthropic") {
                                    "sk-ant-..."
                                } else {
                                    "ローカルサーバーで不要な場合は空欄"
                                },
                            )
                        },
                        visualTransformation = if (showApiKey) {
                            VisualTransformation.None
                        } else {
                            PasswordVisualTransformation()
                        },
                        trailingIcon = {
                            IconButton(onClick = { showApiKey = !showApiKey }) {
                                Icon(
                                    imageVector = if (showApiKey) Icons.Rounded.VisibilityOff else Icons.Rounded.Visibility,
                                    contentDescription = if (showApiKey) "隠す" else "表示",
                                )
                            }
                        },
                    )

                    OutlinedTextField(
                        value = settings.aiModel,
                        onValueChange = { onUpdateSettings(settings.copy(aiModel = it)) },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                        shape = RoundedCornerShape(14.dp),
                        label = { Text("モデル名") },
                        placeholder = { Text("例: gpt-4o-mini / claude-3-5-haiku-latest") },
                    )

                    // Live /models Picker
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                        color = MaterialTheme.colorScheme.surfaceContainer,
                    ) {
                        Column(
                            modifier = Modifier.padding(12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.SpaceBetween,
                                verticalAlignment = Alignment.CenterVertically,
                            ) {
                                Text(
                                    text = when {
                                        loadingModels -> "モデル候補を取得中…"
                                        modelsError != null -> modelsError!!
                                        models.isEmpty() -> "モデル候補（/models から取得可能）"
                                        else -> "モデル候補 ${models.size} 件"
                                    },
                                    style = MaterialTheme.typography.labelMedium,
                                    color = if (modelsError != null) {
                                        MaterialTheme.colorScheme.error
                                    } else {
                                        MaterialTheme.colorScheme.onSurfaceVariant
                                    },
                                    modifier = Modifier.weight(1f),
                                )
                                TextButton(
                                    onClick = { refreshModels(settings) },
                                    enabled = !loadingModels,
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Refresh,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp),
                                    )
                                    Spacer(Modifier.size(4.dp))
                                    Text("取得")
                                }
                            }

                            if (models.isNotEmpty()) {
                                val query = settings.aiModel.trim().lowercase()
                                val exact = models.any { it.id == settings.aiModel.trim() }
                                val visible = if (query.isEmpty() || exact) {
                                    models.take(16)
                                } else {
                                    models.filter { it.id.lowercase().contains(query) }.ifEmpty { models }.take(16)
                                }
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    visible.forEach { option ->
                                        FilterChip(
                                            selected = settings.aiModel.trim() == option.id,
                                            onClick = { onUpdateSettings(settings.copy(aiModel = option.id)) },
                                            label = { Text(option.label) },
                                        )
                                    }
                                }
                            }
                        }
                    }

                    OutlinedTextField(
                        value = settings.aiCustomPrompt,
                        onValueChange = { onUpdateSettings(settings.copy(aiCustomPrompt = it)) },
                        modifier = Modifier.fillMaxWidth(),
                        minLines = 2,
                        maxLines = 4,
                        shape = RoundedCornerShape(14.dp),
                        label = { Text("カスタムプロンプト（任意）") },
                        placeholder = { Text("空欄の場合は標準の日本語音声認識後処理プロンプトを使用") },
                    )

                    Button(
                        onClick = {
                            scope.launch {
                                testingConnection = true
                                testResult = AiFormatterClient.testConnection(settings)
                                testingConnection = false
                            }
                        },
                        enabled = !testingConnection,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(if (testingConnection) "接続テスト中…" else "接続テスト")
                    }

                    testResult?.let { res ->
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(12.dp),
                            color = if (res.ok) {
                                MaterialTheme.colorScheme.primaryContainer
                            } else {
                                MaterialTheme.colorScheme.errorContainer
                            },
                        ) {
                            Text(
                                text = res.message,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (res.ok) {
                                    MaterialTheme.colorScheme.onPrimaryContainer
                                } else {
                                    MaterialTheme.colorScheme.onErrorContainer
                                },
                                modifier = Modifier.padding(12.dp),
                            )
                        }
                    }
                }
            }
        }

        // Tier-0 Fast Format Rules Card (always runs in <0.1ms before optional AI)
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
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Icon(
                        imageVector = Icons.Rounded.Tune,
                        contentDescription = null,
                        tint = MaterialTheme.colorScheme.primary,
                    )
                    Text(
                        text = "高速ルール整形（Tier-0）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.Bold,
                    )
                }

                AiToggleRow(
                    title = "高速ルール整形を有効化",
                    subtitle = "オフライン句読点・フィラー除去・辞書置換（< 0.1ms）",
                    checked = settings.enableFormatter,
                    onCheckedChange = { onUpdateSettings(settings.copy(enableFormatter = it)) },
                )

                Text(
                    text = "整形プロファイル",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                FlowRow(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    profiles.forEach { (id, label) ->
                        FilterChip(
                            selected = settings.formatProfile == id,
                            onClick = { onUpdateSettings(settings.copy(formatProfile = id)) },
                            enabled = settings.enableFormatter,
                            label = { Text(label) },
                        )
                    }
                }

                AiToggleRow(
                    title = "フィラー除去",
                    subtitle = "「えー」「あのー」「えっと」などを自動除去",
                    checked = settings.stripFillers,
                    enabled = settings.enableFormatter,
                    onCheckedChange = { onUpdateSettings(settings.copy(stripFillers = it)) },
                )

                AiToggleRow(
                    title = "全角英数を半角化",
                    subtitle = "ＡＢＣ１２３ → ABC123",
                    checked = settings.normalizeFullwidthAscii,
                    enabled = settings.enableFormatter,
                    onCheckedChange = { onUpdateSettings(settings.copy(normalizeFullwidthAscii = it)) },
                )

                AiToggleRow(
                    title = "チャット末尾の句点を省略",
                    subtitle = "プロファイルが「チャット」時に末尾の「。」を削除",
                    checked = settings.trimChatTrailingPeriod,
                    enabled = settings.enableFormatter,
                    onCheckedChange = { onUpdateSettings(settings.copy(trimChatTrailingPeriod = it)) },
                )
            }
        }

        Spacer(Modifier.height(8.dp))
    }
}

@Composable
private fun AiToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    enabled: Boolean = true,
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
            enabled = enabled,
            onCheckedChange = onCheckedChange,
        )
    }
}
