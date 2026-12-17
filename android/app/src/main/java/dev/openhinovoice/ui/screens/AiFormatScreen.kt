package dev.openhinovoice.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Login
import androidx.compose.material.icons.automirrored.rounded.Logout
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material.icons.rounded.VisibilityOff
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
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
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.unit.dp
import dev.openhinovoice.data.AiConnectionTestResult
import dev.openhinovoice.data.AiFormatterClient
import dev.openhinovoice.data.AiModelOption
import dev.openhinovoice.data.ChatGptAuthClient
import dev.openhinovoice.data.OhvSettings
import kotlinx.coroutines.launch

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AiFormatScreen(
    settings: OhvSettings,
    onUpdateSettings: (OhvSettings) -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var showApiKey by remember { mutableStateOf(false) }
    var models by remember { mutableStateOf<List<AiModelOption>>(emptyList()) }
    var loadingModels by remember { mutableStateOf(false) }
    var modelsError by remember { mutableStateOf<String?>(null) }
    var testingConnection by remember { mutableStateOf(false) }
    var testResult by remember { mutableStateOf<AiConnectionTestResult?>(null) }
    var chatGptStatus by remember { mutableStateOf(ChatGptAuthClient.status(context)) }
    var chatGptBusy by remember { mutableStateOf(false) }
    var chatGptError by remember { mutableStateOf<String?>(null) }

    val providers = listOf(
        "local-tier0" to "ルール整形（LLM なし）",
        "chatgpt" to "ChatGPT でログイン",
        "openai-compat" to "OpenAI 互換 API",
        "anthropic" to "Anthropic 互換 API",
    )

    val profiles = listOf(
        "General" to "標準",
        "Chat" to "チャット",
        "Code" to "コード",
        "Email" to "メール",
    )

    val fieldColors = OutlinedTextFieldDefaults.colors(
        focusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
        unfocusedContainerColor = MaterialTheme.colorScheme.surfaceContainerLowest,
        unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.7f),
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
            .padding(horizontal = 18.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Column(
                modifier = Modifier.weight(1f),
                verticalArrangement = Arrangement.spacedBy(2.dp),
            ) {
                Text(
                    text = "文章整形・AI 編集",
                    style = MaterialTheme.typography.headlineMedium,
                    color = MaterialTheme.colorScheme.onSurface,
                )
                Text(
                    text = "オフライン高速ルール整形と LLM 後処理を設定",
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            Surface(
                shape = CircleShape,
                color = if (settings.aiProvider != "local-tier0") {
                    MaterialTheme.colorScheme.tertiaryContainer
                } else {
                    MaterialTheme.colorScheme.surfaceContainerHigh
                },
            ) {
                Text(
                    text = if (settings.aiProvider != "local-tier0") "AI 有効" else "Tier-0",
                    style = MaterialTheme.typography.labelMedium,
                    fontWeight = FontWeight.SemiBold,
                    color = if (settings.aiProvider != "local-tier0") {
                        MaterialTheme.colorScheme.onTertiaryContainer
                    } else {
                        MaterialTheme.colorScheme.onSurfaceVariant
                    },
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
                )
            }
        }

        // Provider Card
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
                                imageVector = Icons.Rounded.AutoFixHigh,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.size(19.dp),
                            )
                        }
                    }
                    Text(
                        text = "整形エンジン",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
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
                                models = emptyList()
                                modelsError = null
                                chatGptError = null
                                if (value == "chatgpt") {
                                    chatGptStatus = ChatGptAuthClient.status(context)
                                }
                            },
                            shape = CircleShape,
                            label = { Text(label) },
                        )
                    }
                }

                if (settings.aiProvider == "local-tier0") {
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(16.dp),
                        color = MaterialTheme.colorScheme.surfaceContainerHigh,
                    ) {
                        Text(
                            text = "句読点・フィラー除去・辞書置換のみ（完全オフライン / < 0.1ms）。ChatGPT アカウントや Sarashina・OpenAI・ローカル LLM を使う場合は上のチップから選択してください。",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            modifier = Modifier.padding(12.dp),
                        )
                    }
                } else {
                    if (settings.aiProvider == "chatgpt") {
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(18.dp),
                            color = MaterialTheme.colorScheme.surfaceContainer,
                            border = BorderStroke(
                                1.dp,
                                MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.6f),
                            ),
                        ) {
                            Column(
                                modifier = Modifier.padding(14.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                if (!chatGptStatus.signedIn) {
                                    Text(
                                        text = "ChatGPT の Plus / Pro プランの範囲で整形します。OpenHinoVoice の追加料金はかかりません。",
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                    Button(
                                        onClick = {
                                            scope.launch {
                                                chatGptBusy = true
                                                chatGptError = null
                                                val res = ChatGptAuthClient.signIn(context)
                                                res.fold(
                                                    onSuccess = { st ->
                                                        chatGptStatus = st
                                                        val updated = if (settings.aiChatGptModel.isBlank()) {
                                                            settings.copy(aiChatGptModel = ChatGptAuthClient.DEFAULT_MODEL)
                                                                .also(onUpdateSettings)
                                                        } else {
                                                            settings
                                                        }
                                                        refreshModels(updated)
                                                    },
                                                    onFailure = { err ->
                                                        chatGptError = err.message ?: "ChatGPT ログインに失敗しました"
                                                        chatGptStatus = ChatGptAuthClient.status(context)
                                                    },
                                                )
                                                chatGptBusy = false
                                            }
                                        },
                                        enabled = !chatGptBusy,
                                        shape = CircleShape,
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height(48.dp),
                                    ) {
                                        Icon(
                                            imageVector = Icons.AutoMirrored.Rounded.Login,
                                            contentDescription = null,
                                            modifier = Modifier.size(18.dp),
                                        )
                                        Spacer(Modifier.size(8.dp))
                                        Text(
                                            text = if (chatGptBusy) {
                                                "ブラウザでログイン完了を待機中…"
                                            } else {
                                                "ブラウザで ChatGPT にログイン"
                                            },
                                            fontWeight = FontWeight.SemiBold,
                                            maxLines = 1,
                                        )
                                    }
                                    if (chatGptBusy) {
                                        TextButton(
                                            onClick = { ChatGptAuthClient.cancelSignIn() },
                                            modifier = Modifier.align(Alignment.End),
                                        ) {
                                            Text("ログインをキャンセル")
                                        }
                                    }
                                } else {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        verticalAlignment = Alignment.CenterVertically,
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        Icon(
                                            imageVector = Icons.Rounded.CheckCircle,
                                            contentDescription = null,
                                            tint = if (chatGptStatus.planUsage) {
                                                MaterialTheme.colorScheme.tertiary
                                            } else {
                                                MaterialTheme.colorScheme.error
                                            },
                                            modifier = Modifier.size(20.dp),
                                        )
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = chatGptStatus.email.ifBlank { "ChatGPT ログイン済み" },
                                                style = MaterialTheme.typography.bodyMedium,
                                                fontWeight = FontWeight.SemiBold,
                                                color = MaterialTheme.colorScheme.onSurface,
                                            )
                                            Text(
                                                text = if (chatGptStatus.planUsage) {
                                                    "ChatGPT プラン利用中"
                                                } else {
                                                    "プラン利用権限が未許可です。再ログインして許可してください"
                                                },
                                                style = MaterialTheme.typography.labelSmall,
                                                color = if (chatGptStatus.planUsage) {
                                                    MaterialTheme.colorScheme.tertiary
                                                } else {
                                                    MaterialTheme.colorScheme.error
                                                },
                                            )
                                        }
                                    }
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    ) {
                                        OutlinedButton(
                                            onClick = { ChatGptAuthClient.openUsagePage(context) },
                                            shape = CircleShape,
                                            modifier = Modifier.weight(1f),
                                        ) {
                                            Icon(
                                                imageVector = Icons.AutoMirrored.Rounded.OpenInNew,
                                                contentDescription = null,
                                                modifier = Modifier.size(16.dp),
                                            )
                                            Spacer(Modifier.size(4.dp))
                                            Text("利用状況", maxLines = 1, softWrap = false)
                                        }
                                        OutlinedButton(
                                            onClick = {
                                                scope.launch {
                                                    chatGptBusy = true
                                                    chatGptError = null
                                                    ChatGptAuthClient.signOut(context).onFailure { err ->
                                                        chatGptError = err.message
                                                    }
                                                    chatGptStatus = ChatGptAuthClient.status(context)
                                                    models = emptyList()
                                                    testResult = null
                                                    chatGptBusy = false
                                                }
                                            },
                                            enabled = !chatGptBusy,
                                            shape = CircleShape,
                                            modifier = Modifier.weight(1f),
                                        ) {
                                            Icon(
                                                imageVector = Icons.AutoMirrored.Rounded.Logout,
                                                contentDescription = null,
                                                modifier = Modifier.size(16.dp),
                                            )
                                            Spacer(Modifier.size(4.dp))
                                            Text("ログアウト", maxLines = 1, softWrap = false)
                                        }
                                    }
                                }

                                chatGptError?.let { err ->
                                    Surface(
                                        modifier = Modifier.fillMaxWidth(),
                                        shape = RoundedCornerShape(12.dp),
                                        color = MaterialTheme.colorScheme.errorContainer,
                                    ) {
                                        Text(
                                            text = err,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onErrorContainer,
                                            modifier = Modifier.padding(10.dp),
                                        )
                                    }
                                }
                            }
                        }
                    } else {
                        OutlinedTextField(
                            value = settings.aiBaseUrl,
                            onValueChange = { onUpdateSettings(settings.copy(aiBaseUrl = it)) },
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            shape = RoundedCornerShape(16.dp),
                            colors = fieldColors,
                            label = { Text("Base URL") },
                            placeholder = {
                                Text(
                                    if (settings.aiProvider == "anthropic") {
                                        "https://api.anthropic.com/v1"
                                    } else {
                                        "https://api.sarashina.ai/v1 など"
                                    },
                                )
                            },
                        )

                        OutlinedTextField(
                            value = settings.aiApiKey,
                            onValueChange = { onUpdateSettings(settings.copy(aiApiKey = it)) },
                            modifier = Modifier.fillMaxWidth(),
                            singleLine = true,
                            shape = RoundedCornerShape(16.dp),
                            colors = fieldColors,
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
                    }

                    val activeModel = if (settings.aiProvider == "chatgpt") {
                        settings.aiChatGptModel
                    } else {
                        settings.aiModel
                    }
                    OutlinedTextField(
                        value = activeModel,
                        onValueChange = { value ->
                            onUpdateSettings(
                                if (settings.aiProvider == "chatgpt") {
                                    settings.copy(aiChatGptModel = value)
                                } else {
                                    settings.copy(aiModel = value)
                                },
                            )
                        },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true,
                        shape = RoundedCornerShape(16.dp),
                        colors = fieldColors,
                        label = { Text("モデル名") },
                        placeholder = {
                            Text(
                                if (settings.aiProvider == "chatgpt") {
                                    "例: gpt-5.4-mini / gpt-5.4-nano"
                                } else {
                                    "例: sarashina3-nano / gpt-4o-mini"
                                },
                            )
                        },
                    )

                    if (settings.aiProvider == "chatgpt" ||
                        (settings.aiProvider == "openai-compat" && settings.aiBaseUrl.contains("api.openai.com"))
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "Fast モード（優先処理）",
                                    style = MaterialTheme.typography.bodyMedium,
                                    fontWeight = FontWeight.Medium,
                                )
                                Text(
                                    text = "応答を高速化（OpenAI / ChatGPT の利用枠消費は 2 倍になります）",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            Switch(
                                checked = settings.aiFast,
                                onCheckedChange = { enabled ->
                                    onUpdateSettings(settings.copy(aiFast = enabled))
                                },
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "音声編集モード（選択テキストを書き換え）",
                                style = MaterialTheme.typography.bodyMedium,
                                fontWeight = FontWeight.Medium,
                            )
                            Text(
                                text = "IME でテキストを選択した状態で話すと、音声指示どおりに書き換え",
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        Switch(
                            checked = settings.editMode,
                            onCheckedChange = { enabled ->
                                onUpdateSettings(settings.copy(editMode = enabled))
                            },
                        )
                    }

                    // Live /models Picker
                    Surface(
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(16.dp),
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
                                val currentModel = if (settings.aiProvider == "chatgpt") {
                                    settings.aiChatGptModel
                                } else {
                                    settings.aiModel
                                }
                                val query = currentModel.trim().lowercase()
                                val exact = models.any { it.id == currentModel.trim() }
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
                                            selected = currentModel.trim() == option.id,
                                            onClick = {
                                                onUpdateSettings(
                                                    if (settings.aiProvider == "chatgpt") {
                                                        settings.copy(aiChatGptModel = option.id)
                                                    } else {
                                                        settings.copy(aiModel = option.id)
                                                    },
                                                )
                                            },
                                            shape = CircleShape,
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
                        shape = RoundedCornerShape(16.dp),
                        colors = fieldColors,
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
                        shape = CircleShape,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp),
                    ) {
                        Text(
                            text = if (testingConnection) "接続テスト中…" else "接続テスト",
                            fontWeight = FontWeight.SemiBold,
                        )
                    }

                    testResult?.let { res ->
                        Surface(
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(14.dp),
                            color = if (res.ok) {
                                MaterialTheme.colorScheme.tertiaryContainer
                            } else {
                                MaterialTheme.colorScheme.errorContainer
                            },
                        ) {
                            Text(
                                text = res.message,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (res.ok) {
                                    MaterialTheme.colorScheme.onTertiaryContainer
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

        // Tier-0 Fast Format Rules Card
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
                                imageVector = Icons.Rounded.Tune,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.onPrimaryContainer,
                                modifier = Modifier.size(19.dp),
                            )
                        }
                    }
                    Text(
                        text = "高速ルール整形（Tier-0）",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface,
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
                            shape = CircleShape,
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

        Spacer(Modifier.height(6.dp))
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
