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
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkHorizontally
import androidx.compose.animation.shrinkVertically
import androidx.compose.animation.togetherWith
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Backspace
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.KeyboardReturn
import androidx.compose.material.icons.rounded.Language
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.Undo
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
import kotlin.math.PI
import kotlin.math.sin

private val HinomaruCrimson = Color(0xFFBC002D)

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
        tonalElevation = 4.dp,
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .height(220.dp)
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.SpaceBetween,
        ) {
            TopStatusAndChipsRow(
                state = state,
                onUndoClick = onUndoClick,
                onSwapToRawClick = onSwapToRawClick,
                onOpenSettingsClick = onOpenSettingsClick,
            )

            AnimatedVisibility(
                visible = isSetupIncomplete,
                enter = fadeIn() + expandVertically(),
                exit = fadeOut() + shrinkVertically(),
            ) {
                MissingRequirementBanner(
                    hasPermission = state.hasRecordAudioPermission,
                    isModelAvailable = state.isModelAvailable,
                    onOpenSettingsClick = onOpenSettingsClick,
                )
            }

            if (!isSetupIncomplete) {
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

@Composable
private fun TopStatusAndChipsRow(
    state: VoiceImeUiState,
    onUndoClick: () -> Unit,
    onSwapToRawClick: () -> Unit,
    onOpenSettingsClick: () -> Unit,
) {
    val statusLabel = when {
        state.phase == VoiceImePhase.Listening && state.partialText.isNotBlank() -> state.partialText
        state.phase == VoiceImePhase.Listening -> "認識中…"
        state.phase == VoiceImePhase.LoadingModel -> "モデルを読み込み中…"
        state.phase == VoiceImePhase.Finalizing -> "変換中…"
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
            shape = RoundedCornerShape(16.dp),
            color = MaterialTheme.colorScheme.surfaceContainerHigh,
        ) {
            Row(
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                when (state.phase) {
                    VoiceImePhase.Listening -> {
                        PulsingCrimsonDot()
                    }
                    VoiceImePhase.LoadingModel, VoiceImePhase.Finalizing -> {
                        CircularProgressIndicator(
                            modifier = Modifier.size(14.dp),
                            strokeWidth = 2.dp,
                            color = HinomaruCrimson,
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
                                .background(HinomaruCrimson.copy(alpha = 0.55f)),
                        )
                    }
                }

                Text(
                    text = statusLabel,
                    style = MaterialTheme.typography.bodyMedium.copy(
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
                label = "元に戻す",
                icon = Icons.Rounded.Undo,
                onClick = onUndoClick,
            )
        }

        AnimatedVisibility(
            visible = state.canSwapToRawTranscript && state.phase == VoiceImePhase.Idle,
            enter = fadeIn() + expandHorizontally(),
            exit = fadeOut() + shrinkHorizontally(),
        ) {
            QuickImeChip(
                label = "文字起こしデータに戻す",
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
        shape = RoundedCornerShape(14.dp),
        colors = AssistChipDefaults.assistChipColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerHighest,
            leadingIconContentColor = HinomaruCrimson,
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
            .height(92.dp),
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
                .height(52.dp)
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
                .height(52.dp)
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
    val springDp = spring<androidx.compose.ui.unit.Dp>(
        dampingRatio = Spring.DampingRatioMediumBouncy,
        stiffness = Spring.StiffnessMediumLow,
    )
    val buttonWidth by animateDpAsState(
        targetValue = if (isListening) 96.dp else 72.dp,
        animationSpec = springDp,
        label = "micWidth",
    )
    val buttonHeight by animateDpAsState(
        targetValue = if (isListening) 62.dp else 72.dp,
        animationSpec = springDp,
        label = "micHeight",
    )
    val cornerRadius by animateDpAsState(
        targetValue = if (isListening) 31.dp else 22.dp,
        animationSpec = springDp,
        label = "micCorner",
    )
    val containerColor by animateColorAsState(
        targetValue = if (isListening) {
            HinomaruCrimson
        } else {
            MaterialTheme.colorScheme.surfaceContainerHighest
        },
        animationSpec = tween(durationMillis = 220),
        label = "micColor",
    )
    val contentColor by animateColorAsState(
        targetValue = if (isListening) Color.White else HinomaruCrimson,
        animationSpec = tween(durationMillis = 220),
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
        modifier = Modifier.size(width = 116.dp, height = 88.dp),
        contentAlignment = Alignment.Center,
    ) {
        if (haloExpand > 0.01f) {
            Canvas(modifier = Modifier.matchParentSize()) {
                val extra = 14.dp.toPx() * haloExpand
                val w = buttonWidth.toPx() + extra * 2f
                val h = buttonHeight.toPx() + extra * 2f
                val left = (size.width - w) / 2f
                val top = (size.height - h) / 2f
                val r = cornerRadius.toPx() + extra * 0.5f

                drawRoundRect(
                    color = HinomaruCrimson.copy(alpha = 0.22f * haloExpand),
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
            shadowElevation = if (isListening) 6.dp else 2.dp,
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
                        modifier = Modifier.size(30.dp),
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

    val activeColor = HinomaruCrimson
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
                idleColor.copy(alpha = 0.5f)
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
        color = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.72f),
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
                shape = RoundedCornerShape(14.dp),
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
            icon = Icons.Rounded.Backspace,
            contentDescription = "1文字削除",
            onClick = onBackspaceClick,
        )

        FilledTonalIconButton(
            onClick = onEnterClick,
            modifier = Modifier.size(width = 64.dp, height = 48.dp),
            shape = RoundedCornerShape(16.dp),
            colors = IconButtonDefaults.filledTonalIconButtonColors(
                containerColor = HinomaruCrimson.copy(alpha = 0.14f),
                contentColor = HinomaruCrimson,
            ),
        ) {
            Icon(
                imageVector = Icons.Rounded.KeyboardReturn,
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
        shape = RoundedCornerShape(16.dp),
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
private fun PulsingCrimsonDot() {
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
            .size(9.dp)
            .clip(CircleShape)
            .background(HinomaruCrimson.copy(alpha = alpha)),
    )
}
