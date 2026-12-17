package dev.openhinovoice.ime

import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.spring
import androidx.compose.animation.core.tween
import androidx.compose.animation.expandHorizontally
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Backspace
import androidx.compose.material.icons.automirrored.rounded.KeyboardReturn
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Language
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.WarningAmber
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.scale
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.openhinovoice.ui.theme.OhvMonoTelemetryStyle
import kotlin.math.PI
import kotlin.math.log10
import kotlin.math.sin

@Composable
fun VoiceImeStrip(
    state: VoiceImeUiState,
    onMicToggle: () -> Unit,
    onUndoClick: () -> Unit,
    onSwapToRawClick: () -> Unit,
    onClearOrCancelClick: () -> Unit,
    onBackspaceClick: () -> Unit,
    onEnterClick: () -> Unit,
    onSwitchKeyboardClick: () -> Unit,
    onOpenSettingsClick: () -> Unit,
    modifier: Modifier = Modifier,
) {
    val isSetupIncomplete = !state.hasRecordAudioPermission || !state.isModelAvailable

    Surface(
        modifier = modifier
            .fillMaxWidth()
            .navigationBarsPadding(),
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLow,
        border = BorderStroke(
            width = 1.dp,
            color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f),
        ),
        tonalElevation = 0.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            TopStatusAndChipsRow(
                state = state,
                onUndoClick = onUndoClick,
                onSwapToRawClick = onSwapToRawClick,
                onOpenSettingsClick = onOpenSettingsClick,
            )

            if (isSetupIncomplete) {
                MissingRequirementBanner(
                    hasPermission = state.hasRecordAudioPermission,
                    isModelAvailable = state.isModelAvailable,
                    onOpenSettingsClick = onOpenSettingsClick,
                )
            } else {
                // Always-mounted stable-height live preview panel so InputMethodService
                // never clips or jumps when transitioning between Idle and Listening.
                LiveTranscriptionPreviewPanel(
                    phase = state.phase,
                    partialText = state.partialText,
                    lastCommittedPreview = state.lastCommittedPreview,
                    statusMessage = state.statusMessage,
                    rms = state.rms,
                    speechActive = state.speechActive,
                )

                CenterVoiceHero(
                    phase = state.phase,
                    rms = state.rms,
                    speechActive = state.speechActive,
                    onMicToggle = onMicToggle,
                )
            }

            BottomUtilityRow(
                isListening = state.phase == VoiceImePhase.Listening,
                onSwitchKeyboardClick = onSwitchKeyboardClick,
                onClearOrCancelClick = onClearOrCancelClick,
                onBackspaceClick = onBackspaceClick,
                onEnterClick = onEnterClick,
            )
        }
    }
}

/**
 * Dedicated in-strip live transcription preview panel.
 * Displays real-time streaming ASR text cleanly inside the voice input sheet
 * without cluttering the target app's input field until commit.
 */
@Composable
private fun LiveTranscriptionPreviewPanel(
    phase: VoiceImePhase,
    partialText: String,
    lastCommittedPreview: String,
    statusMessage: String?,
    rms: Float,
    speechActive: Boolean,
) {
    val isListening = phase == VoiceImePhase.Listening
    val isFinalizing = phase == VoiceImePhase.Finalizing
    val isAiFormatting = isFinalizing && statusMessage?.contains("AI") == true
    val scrollState = rememberScrollState()

    val shownText = when {
        partialText.isNotBlank() -> partialText
        phase == VoiceImePhase.Idle && lastCommittedPreview.isNotBlank() -> lastCommittedPreview
        else -> ""
    }

    LaunchedEffect(shownText) {
        if (shownText.isNotEmpty()) {
            scrollState.animateScrollTo(scrollState.maxValue)
        }
    }

    val caretTransition = rememberInfiniteTransition(label = "liveCaret")
    val caretAlpha by caretTransition.animateFloat(
        initialValue = 0.15f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 520, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "caretAlpha",
    )

    val borderColor by animateColorAsState(
        targetValue = when {
            isAiFormatting -> MaterialTheme.colorScheme.tertiary.copy(alpha = 0.65f)
            isListening && speechActive -> MaterialTheme.colorScheme.primary.copy(alpha = 0.7f)
            isListening -> MaterialTheme.colorScheme.primary.copy(alpha = 0.4f)
            else -> MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.55f)
        },
        animationSpec = tween(180),
        label = "previewBorder",
    )

    val rmsDb = if (rms > 1e-5f) (20.0 * log10(rms.toDouble())).toInt() else -60

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .height(92.dp),
        shape = RoundedCornerShape(20.dp),
        color = MaterialTheme.colorScheme.surfaceContainerLowest,
        border = BorderStroke(1.25.dp, borderColor),
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 9.dp),
            verticalArrangement = Arrangement.spacedBy(5.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    when {
                        isAiFormatting -> {
                            Icon(
                                imageVector = Icons.Rounded.AutoFixHigh,
                                contentDescription = null,
                                tint = MaterialTheme.colorScheme.tertiary,
                                modifier = Modifier.size(14.dp),
                            )
                        }
                        isListening -> {
                            PulsingAccentDot(color = MaterialTheme.colorScheme.primary)
                        }
                        phase == VoiceImePhase.Idle && lastCommittedPreview.isNotBlank() -> {
                            Box(
                                modifier = Modifier
                                    .size(7.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.tertiary),
                            )
                        }
                        else -> {
                            Box(
                                modifier = Modifier
                                    .size(7.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.outlineVariant),
                            )
                        }
                    }
                    Text(
                        text = when {
                            isAiFormatting -> "AI 整形中…"
                            isFinalizing -> "確定処理中…"
                            isListening && speechActive -> "LIVE 認識中"
                            isListening -> "LIVE プレビュー"
                            lastCommittedPreview.isNotBlank() -> "直前の確定テキスト"
                            else -> "リアルタイムプレビュー"
                        },
                        style = MaterialTheme.typography.labelSmall,
                        fontWeight = FontWeight.Bold,
                        color = when {
                            isAiFormatting -> MaterialTheme.colorScheme.tertiary
                            isListening -> MaterialTheme.colorScheme.primary
                            lastCommittedPreview.isNotBlank() -> MaterialTheme.colorScheme.tertiary
                            else -> MaterialTheme.colorScheme.onSurfaceVariant
                        },
                    )
                }

                if (isListening) {
                    Text(
                        text = "$rmsDb dB",
                        style = OhvMonoTelemetryStyle,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .verticalScroll(scrollState),
                contentAlignment = Alignment.TopStart,
            ) {
                if (shownText.isNotBlank()) {
                    val displayText = if (isListening) "$shownText▍" else shownText
                    Text(
                        text = displayText,
                        style = MaterialTheme.typography.bodyLarge.copy(
                            fontWeight = FontWeight.Medium,
                        ),
                        color = MaterialTheme.colorScheme.onSurface.copy(
                            alpha = if (isListening) 0.98f else 0.82f,
                        ),
                    )
                } else {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Text(
                            text = if (isListening) {
                                "話しかけるとここにリアルタイム表示されます"
                            } else {
                                "マイクを押して話すとここに文字起こしが表示されます"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.72f),
                        )
                        if (isListening) {
                            Box(
                                modifier = Modifier
                                    .size(width = 2.dp, height = 16.dp)
                                    .clip(CircleShape)
                                    .background(MaterialTheme.colorScheme.primary.copy(alpha = caretAlpha)),
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun TopStatusAndChipsRow(
    state: VoiceImeUiState,
    onUndoClick: () -> Unit,
    onSwapToRawClick: () -> Unit,
    onOpenSettingsClick: () -> Unit,
) {
    val primaryColor = MaterialTheme.colorScheme.primary
    val statusLabel = when {
        state.phase == VoiceImePhase.Listening && state.speechActive -> "音声を検出中 · 確定で入力欄へ反映"
        state.phase == VoiceImePhase.Listening -> "話しかけてください"
        state.phase == VoiceImePhase.LoadingModel -> "モデルを読み込み中…"
        state.phase == VoiceImePhase.Finalizing -> state.statusMessage ?: "変換中…"
        state.phase == VoiceImePhase.Error -> state.statusMessage ?: "エラーが発生しました"
        else -> "タップして音声入力"
    }

    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Surface(
            modifier = Modifier.weight(1f),
            shape = CircleShape,
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                when (state.phase) {
                    VoiceImePhase.Listening -> {
                        PulsingAccentDot(color = primaryColor)
                    }
                    VoiceImePhase.LoadingModel, VoiceImePhase.Finalizing -> {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            strokeWidth = 2.dp,
                            color = if (state.statusMessage?.contains("AI") == true) {
                                MaterialTheme.colorScheme.tertiary
                            } else {
                                primaryColor
                            },
                        )
                    }
                    VoiceImePhase.Error -> {
                        Icon(
                            imageVector = Icons.Rounded.WarningAmber,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.error,
                            modifier = Modifier.size(16.dp),
                        )
                    }
                    VoiceImePhase.Idle -> {
                        Box(
                            modifier = Modifier
                                .size(8.dp)
                                .clip(CircleShape)
                                .background(primaryColor.copy(alpha = 0.75f)),
                        )
                    }
                }

                Text(
                    text = statusLabel,
                    style = MaterialTheme.typography.labelLarge.copy(
                        fontWeight = if (state.phase == VoiceImePhase.Listening) {
                            FontWeight.SemiBold
                        } else {
                            FontWeight.Medium
                        },
                    ),
                    color = if (state.phase == VoiceImePhase.Error) {
                        MaterialTheme.colorScheme.error
                    } else {
                        MaterialTheme.colorScheme.onSurface
                    },
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis,
                )
            }
        }

        AnimatedVisibility(
            visible = state.canUndo && state.phase == VoiceImePhase.Idle,
            enter = fadeIn() + expandHorizontally(),
            exit = fadeOut() + shrinkHorizontally(),
        ) {
            QuickImeChip(
                label = "戻す",
                icon = Icons.AutoMirrored.Rounded.Undo,
                onClick = onUndoClick,
            )
        }

        AnimatedVisibility(
            visible = state.canSwapToRawTranscript && state.phase == VoiceImePhase.Idle,
            enter = fadeIn() + expandHorizontally(),
            exit = fadeOut() + shrinkHorizontally(),
        ) {
            QuickImeChip(
                label = "原文",
                icon = Icons.Rounded.SwapHoriz,
                onClick = onSwapToRawClick,
            )
        }

        AnimatedVisibility(
            visible = !state.canSwapToRawTranscript,
            enter = fadeIn() + expandHorizontally(),
            exit = fadeOut() + shrinkHorizontally(),
        ) {
            QuickImeChip(
                label = "設定",
                icon = Icons.Rounded.Settings,
                onClick = onOpenSettingsClick,
            )
        }
    }
}

@Composable
private fun QuickImeChip(
    label: String,
    icon: ImageVector,
    onClick: () -> Unit,
) {
    AssistChip(
        onClick = onClick,
        label = {
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                maxLines = 1,
            )
        },
        leadingIcon = {
            Icon(
                imageVector = icon,
                contentDescription = null,
                modifier = Modifier.size(16.dp),
            )
        },
        shape = CircleShape,
        colors = AssistChipDefaults.assistChipColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
            labelColor = MaterialTheme.colorScheme.onSurface,
            leadingIconContentColor = MaterialTheme.colorScheme.primary,
        ),
        border = null,
    )
}

@Composable
private fun CenterVoiceHero(
    phase: VoiceImePhase,
    rms: Float,
    speechActive: Boolean,
    onMicToggle: () -> Unit,
) {
    val isListening = phase == VoiceImePhase.Listening
    val isBusy = phase == VoiceImePhase.LoadingModel || phase == VoiceImePhase.Finalizing

    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(84.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.Center,
    ) {
        ReactiveWaveformCanvas(
            rms = rms,
            isListening = isListening,
            speechActive = speechActive,
            mirrored = true,
            modifier = Modifier
                .weight(1f)
                .height(48.dp)
                .padding(end = 12.dp),
        )

        ExpressiveMorphingMicButton(
            isListening = isListening,
            isBusy = isBusy,
            rms = rms,
            onClick = onMicToggle,
        )

        ReactiveWaveformCanvas(
            rms = rms,
            isListening = isListening,
            speechActive = speechActive,
            mirrored = false,
            modifier = Modifier
                .weight(1f)
                .height(48.dp)
                .padding(start = 12.dp),
        )
    }
}

@Composable
private fun ExpressiveMorphingMicButton(
    isListening: Boolean,
    isBusy: Boolean,
    rms: Float,
    onClick: () -> Unit,
) {
    val primaryColor = MaterialTheme.colorScheme.primary
    val onPrimaryColor = MaterialTheme.colorScheme.onPrimary
    val springDp = spring<androidx.compose.ui.unit.Dp>(
        dampingRatio = Spring.DampingRatioMediumBouncy,
        stiffness = Spring.StiffnessMediumLow,
    )
    val buttonWidth by animateDpAsState(
        targetValue = if (isListening) 96.dp else 68.dp,
        animationSpec = springDp,
        label = "micWidth",
    )
    val buttonHeight by animateDpAsState(
        targetValue = if (isListening) 58.dp else 68.dp,
        animationSpec = springDp,
        label = "micHeight",
    )
    val cornerRadius by animateDpAsState(
        targetValue = if (isListening) 29.dp else 22.dp,
        animationSpec = springDp,
        label = "micCorner",
    )
    val containerColor by animateColorAsState(
        targetValue = if (isListening) {
            primaryColor
        } else {
            MaterialTheme.colorScheme.primaryContainer
        },
        animationSpec = tween(durationMillis = 200),
        label = "micColor",
    )
    val contentColor by animateColorAsState(
        targetValue = if (isListening) {
            onPrimaryColor
        } else {
            MaterialTheme.colorScheme.onPrimaryContainer
        },
        animationSpec = tween(durationMillis = 200),
        label = "micIconColor",
    )
    val scale by animateFloatAsState(
        targetValue = if (isListening) 1f + (rms.coerceIn(0f, 1f) * 0.06f) else 1f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioLowBouncy,
            stiffness = Spring.StiffnessMedium,
        ),
        label = "micScale",
    )
    val haloExpand by animateFloatAsState(
        targetValue = if (isListening) 0.25f + (rms.coerceIn(0f, 1f) * 0.75f) else 0f,
        animationSpec = spring(
            dampingRatio = Spring.DampingRatioNoBouncy,
            stiffness = Spring.StiffnessMediumLow,
        ),
        label = "haloExpand",
    )

    val a11yLabel = if (isListening) "音声入力を停止して確定" else "タップして音声入力"

    Box(
        modifier = Modifier.size(width = 114.dp, height = 82.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (haloExpand > 0.01f) {
            Canvas(modifier = Modifier.matchParentSize()) {
                val extra = 13.dp.toPx() * haloExpand
                val w = buttonWidth.toPx() + extra * 2f
                val h = buttonHeight.toPx() + extra * 2f
                val left = (size.width - w) / 2f
                val top = (size.height - h) / 2f
                val r = cornerRadius.toPx() + extra * 0.5f

                drawRoundRect(
                    color = primaryColor.copy(alpha = 0.24f * haloExpand),
                    topLeft = Offset(left, top),
                    size = Size(w, h),
                    cornerRadius = CornerRadius(r, r),
                )
            }
        }

        Surface(
            modifier = Modifier
                .scale(scale)
                .size(width = buttonWidth, height = buttonHeight)
                .clip(RoundedCornerShape(cornerRadius))
                .semantics { contentDescription = a11yLabel }
                .clickable(
                    enabled = !isBusy,
                    role = Role.Button,
                    interactionSource = remember { MutableInteractionSource() },
                    indication = null,
                    onClick = onClick,
                ),
            shape = RoundedCornerShape(cornerRadius),
            color = containerColor,
            shadowElevation = if (isListening) 4.dp else 0.dp,
        ) {
            Box(contentAlignment = Alignment.Center) {
                AnimatedContent(
                    targetState = isListening,
                    transitionSpec = { fadeIn(tween(150)) togetherWith fadeOut(tween(120)) },
                    label = "micIcon",
                ) { listening ->
                    Icon(
                        imageVector = if (listening) Icons.Rounded.Stop else Icons.Rounded.Mic,
                        contentDescription = null,
                        tint = contentColor,
                        modifier = Modifier.size(28.dp),
                    )
                }
            }
        }
    }
}

@Composable
private fun ReactiveWaveformCanvas(
    rms: Float,
    isListening: Boolean,
    speechActive: Boolean,
    mirrored: Boolean,
    modifier: Modifier = Modifier,
) {
    val barCount = 7
    val infiniteTransition = rememberInfiniteTransition(label = "wavePhase")
    val phase by infiniteTransition.animateFloat(
        initialValue = 0f,
        targetValue = (2f * PI).toFloat(),
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 1200, easing = FastOutSlowInEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "phase",
    )

    val animatedHeights = List(barCount) { index ->
        val distanceFromCenter = if (mirrored) (barCount - 1 - index) else index
        val envelope = 1f - (distanceFromCenter / barCount.toFloat()) * 0.65f
        val wave = (sin(phase + distanceFromCenter * 0.75f) + 1f) * 0.5f
        val target = if (isListening) {
            val energy = (rms.coerceIn(0f, 1f) * 1.35f).coerceIn(0.14f, 1f)
            val speechBoost = if (speechActive) 1.15f else 0.72f
            (energy * envelope * (0.45f + 0.55f * wave) * speechBoost).coerceIn(0.12f, 1f)
        } else {
            0.12f
        }
        animateFloatAsState(
            targetValue = target,
            animationSpec = spring(
                dampingRatio = Spring.DampingRatioNoBouncy,
                stiffness = Spring.StiffnessMedium,
            ),
            label = "bar_$index",
        ).value
    }

    val activeColor = if (speechActive) {
        MaterialTheme.colorScheme.primary
    } else {
        MaterialTheme.colorScheme.tertiary
    }
    val idleColor = MaterialTheme.colorScheme.outlineVariant

    Canvas(modifier = modifier) {
        val spacing = 5.dp.toPx()
        val totalSpacing = spacing * (barCount - 1)
        val barWidth = ((size.width - totalSpacing) / barCount).coerceIn(3.dp.toPx(), 6.dp.toPx())
        val contentWidth = barWidth * barCount + totalSpacing
        val startX = if (mirrored) size.width - contentWidth else 0f

        animatedHeights.forEachIndexed { idx, fraction ->
            val barHeight = (size.height * fraction).coerceAtLeast(barWidth)
            val x = startX + idx * (barWidth + spacing)
            val y = (size.height - barHeight) / 2f
            val color = if (isListening) {
                activeColor.copy(alpha = 0.45f + 0.55f * fraction)
            } else {
                idleColor.copy(alpha = 0.55f)
            }
            drawRoundRect(
                color = color,
                topLeft = Offset(x, y),
                size = Size(barWidth, barHeight),
                cornerRadius = CornerRadius(barWidth / 2f, barWidth / 2f),
            )
        }
    }
}

@Composable
private fun MissingRequirementBanner(
    hasPermission: Boolean,
    isModelAvailable: Boolean,
    onOpenSettingsClick: () -> Unit,
) {
    val message = when {
        !hasPermission -> "マイク権限が必要です。アプリ設定から許可してください。"
        !isModelAvailable -> "音声モデル（Haas-ja-v1.0-Ternary）が見つかりません。"
        else -> ""
    }
    val actionLabel = if (!hasPermission) "設定を開く" else "モデルを取得"

    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.78f),
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Icon(
                imageVector = Icons.Rounded.WarningAmber,
                contentDescription = null,
                tint = MaterialTheme.colorScheme.onErrorContainer,
                modifier = Modifier.size(22.dp),
            )
            Text(
                text = message,
                modifier = Modifier.weight(1f),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onErrorContainer,
                maxLines = 2,
                overflow = TextOverflow.Ellipsis,
            )
            FilledTonalButton(
                onClick = onOpenSettingsClick,
                shape = CircleShape,
            ) {
                Text(text = actionLabel, style = MaterialTheme.typography.labelMedium)
            }
        }
    }
}

@Composable
private fun BottomUtilityRow(
    isListening: Boolean,
    onSwitchKeyboardClick: () -> Unit,
    onClearOrCancelClick: () -> Unit,
    onBackspaceClick: () -> Unit,
    onEnterClick: () -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        UtilityActionButton(
            icon = Icons.Rounded.Language,
            contentDescription = "キーボードを切り替え",
            onClick = onSwitchKeyboardClick,
        )

        UtilityActionButton(
            icon = Icons.Rounded.Close,
            contentDescription = if (isListening) "音声入力をキャンセル" else "クリア",
            onClick = onClearOrCancelClick,
        )

        UtilityActionButton(
            icon = Icons.AutoMirrored.Rounded.Backspace,
            contentDescription = "1文字削除",
            onClick = onBackspaceClick,
        )

        FilledTonalIconButton(
            onClick = onEnterClick,
            modifier = Modifier.size(width = 68.dp, height = 48.dp),
            shape = CircleShape,
            colors = IconButtonDefaults.filledTonalIconButtonColors(
                containerColor = MaterialTheme.colorScheme.primaryContainer,
                contentColor = MaterialTheme.colorScheme.onPrimaryContainer,
            ),
        ) {
            Icon(
                imageVector = Icons.AutoMirrored.Rounded.KeyboardReturn,
                contentDescription = "確定・改行",
                modifier = Modifier.size(22.dp),
            )
        }
    }
}

@Composable
private fun UtilityActionButton(
    icon: ImageVector,
    contentDescription: String,
    onClick: () -> Unit,
) {
    FilledTonalIconButton(
        onClick = onClick,
        modifier = Modifier.size(48.dp),
        shape = CircleShape,
        colors = IconButtonDefaults.filledTonalIconButtonColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
            contentColor = MaterialTheme.colorScheme.onSurfaceVariant,
        ),
    ) {
        Icon(
            imageVector = icon,
            contentDescription = contentDescription,
            modifier = Modifier.size(22.dp),
        )
    }
}

@Composable
private fun PulsingAccentDot(color: Color) {
    val transition = rememberInfiniteTransition(label = "pulseDot")
    val alpha by transition.animateFloat(
        initialValue = 0.35f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(650),
            repeatMode = RepeatMode.Reverse,
        ),
        label = "dotAlpha",
    )
    Box(
        modifier = Modifier
            .size(8.dp)
            .clip(CircleShape)
            .background(color.copy(alpha = alpha)),
    )
}
