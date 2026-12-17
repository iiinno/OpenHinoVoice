package dev.openhinovoice.ui.theme

import androidx.compose.animation.core.SpringSpec
import androidx.compose.animation.core.spring
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

enum class ThemePreference {
    SYSTEM,
    LIGHT,
    DARK,
}

/**
 * Semantic voice-state & waveform colors synced 1:1 with Desktop
 * `crates/ohv-m3e-theme/src/tokens.rs` ("Hinomaru" light / "Sumi & Hinomaru" dark).
 */
@Immutable
data class OhvSemanticColors(
    val idle: Color,
    val recording: Color,
    val recognizing: Color,
    val formatting: Color,
    val editing: Color,
    val warning: Color,
    val waveformActive: Color,
    val waveformMuted: Color,
    val livePartialText: Color,
    val committedText: Color,
)

val OhvLightSemanticColors = OhvSemanticColors(
    idle = Color(0xFF574E4F),
    recording = Color(0xFFBC002D),
    recognizing = Color(0xFF6B4C4F),
    formatting = Color(0xFF288C46),
    editing = Color(0xFF7B3F8C),
    warning = Color(0xFFA64A00),
    waveformActive = Color(0xFFBC002D),
    waveformMuted = Color(0xFFD8CECF),
    livePartialText = Color(0xFF574E4F),
    committedText = Color(0xFF1B1818),
)

val OhvDarkSemanticColors = OhvSemanticColors(
    idle = Color(0xFFC2B6B7),
    recording = Color(0xFFFF5468),
    recognizing = Color(0xFFE0BFC2),
    formatting = Color(0xFF6ED68B),
    editing = Color(0xFFDFB8EB),
    warning = Color(0xFFFFBD66),
    waveformActive = Color(0xFFFF5468),
    waveformMuted = Color(0xFF473F40),
    livePartialText = Color(0xFFC2B6B7),
    committedText = Color(0xFFF2ECEC),
)

val LocalOhvSemanticColors = staticCompositionLocalOf { OhvLightSemanticColors }

/**
 * Light M3E color scheme ("Hinomaru" / 日の丸) synced 1:1 with Desktop
 * `crates/ohv-m3e-theme/src/tokens.rs` — crisp warm-white paper surfaces,
 * Hinomaru crimson primary, and emerald green tertiary.
 */
val OhvLightColorScheme = lightColorScheme(
    primary = Color(0xFFBC002D),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFFFDAD9),
    onPrimaryContainer = Color(0xFF41000B),
    secondary = Color(0xFF6B4C4F),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFF5E3E4),
    onSecondaryContainer = Color(0xFF2B1517),
    tertiary = Color(0xFF288C46),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFD4F3DC),
    onTertiaryContainer = Color(0xFF0B3819),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFFCFBFA),
    onBackground = Color(0xFF1B1818),
    surface = Color(0xFFFCFBFA),
    onSurface = Color(0xFF1B1818),
    surfaceVariant = Color(0xFFEFEAEB),
    onSurfaceVariant = Color(0xFF574E4F),
    surfaceDim = Color(0xFFE7E0E0),
    surfaceBright = Color(0xFFFFFFFF),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFF7F4F4),
    surfaceContainer = Color(0xFFF1ECEC),
    surfaceContainerHigh = Color(0xFFEAE4E4),
    surfaceContainerHighest = Color(0xFFE3DCDD),
    outline = Color(0xFF887C7D),
    outlineVariant = Color(0xFFD8CECF),
    inverseSurface = Color(0xFF2F2B2B),
    inverseOnSurface = Color(0xFFF7F1F1),
    inversePrimary = Color(0xFFFF5468),
    scrim = Color(0xFF000000),
)

/**
 * Dark M3E color scheme ("Sumi & Hinomaru" / 墨・朱) synced 1:1 with Desktop
 * `crates/ohv-m3e-theme/src/tokens.rs` — neutral charcoal-sumi surfaces,
 * luminous Hinomaru red primary (#FF5468), and emerald green tertiary (#6ED68B).
 */
val OhvDarkColorScheme = darkColorScheme(
    primary = Color(0xFFFF5468),
    onPrimary = Color(0xFF3D000D),
    primaryContainer = Color(0xFF960024),
    onPrimaryContainer = Color(0xFFFFFFFF),
    secondary = Color(0xFFE0BFC2),
    onSecondary = Color(0xFF3B2528),
    secondaryContainer = Color(0xFF4A3336),
    onSecondaryContainer = Color(0xFFFCE8EA),
    tertiary = Color(0xFF6ED68B),
    onTertiary = Color(0xFF093818),
    tertiaryContainer = Color(0xFF164D28),
    onTertiaryContainer = Color(0xFFCFF5D8),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF141213),
    onBackground = Color(0xFFF2ECEC),
    surface = Color(0xFF141213),
    onSurface = Color(0xFFF2ECEC),
    surfaceVariant = Color(0xFF2C2728),
    onSurfaceVariant = Color(0xFFC2B6B7),
    surfaceDim = Color(0xFF141213),
    surfaceBright = Color(0xFF3A3436),
    surfaceContainerLowest = Color(0xFF0E0C0D),
    surfaceContainerLow = Color(0xFF1C191A),
    surfaceContainer = Color(0xFF221E20),
    surfaceContainerHigh = Color(0xFF2B2628),
    surfaceContainerHighest = Color(0xFF352F31),
    outline = Color(0xFF948688),
    outlineVariant = Color(0xFF473F40),
    inverseSurface = Color(0xFFF2ECEC),
    inverseOnSurface = Color(0xFF221E20),
    inversePrimary = Color(0xFFBC002D),
    scrim = Color(0xFF000000),
)

val OhvM3eShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(18.dp),
    large = RoundedCornerShape(24.dp),
    extraLarge = RoundedCornerShape(32.dp),
)

/**
 * Component-level M3E expressive shape tokens.
 */
object OhvComponentShapes {
    val FloatingOverlayPill = CircleShape
    val ImeContainerTop = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    val ImeVoiceBar = RoundedCornerShape(28.dp)
    val MicFabExpressive = RoundedCornerShape(22.dp)
    val MicFabRecordingMorph = CircleShape
    val CandidateChip = CircleShape
    val LexiconChip = RoundedCornerShape(10.dp)
    val SettingsCard = RoundedCornerShape(24.dp)
    val ModalSheet = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
}

/**
 * M3E spring physics tokens synced with `m3e_tokens.json` (`motion.springs`).
 */
object OhvM3eMotion {
    val ExpressiveSpatial: SpringSpec<Float> = spring(
        dampingRatio = 0.8f,
        stiffness = 380f,
    )

    val FastSpatial: SpringSpec<Float> = spring(
        dampingRatio = 0.6f,
        stiffness = 800f,
    )

    val SlowSpatial: SpringSpec<Float> = spring(
        dampingRatio = 0.8f,
        stiffness = 200f,
    )

    val FastEffects: SpringSpec<Float> = spring(
        dampingRatio = 1.0f,
        stiffness = 3800f,
    )

    val StandardEffects: SpringSpec<Float> = spring(
        dampingRatio = 1.0f,
        stiffness = 1600f,
    )

    val StandardSpatial: SpringSpec<Float> = spring(
        dampingRatio = 0.9f,
        stiffness = 700f,
    )

    fun <T> expressiveSpatial(): SpringSpec<T> = spring(
        dampingRatio = 0.8f,
        stiffness = 380f,
    )

    fun <T> fastSpatial(): SpringSpec<T> = spring(
        dampingRatio = 0.6f,
        stiffness = 800f,
    )

    fun <T> standardEffects(): SpringSpec<T> = spring(
        dampingRatio = 1.0f,
        stiffness = 1600f,
    )

    const val ReducedMotionFastMs: Int = 80
    const val ReducedMotionDefaultMs: Int = 150
    const val ReducedMotionSlowMs: Int = 220
}

val OhvM3eTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 34.sp,
        lineHeight = 42.sp,
        letterSpacing = (-0.25).sp,
    ),
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 26.sp,
        lineHeight = 34.sp,
        letterSpacing = (-0.2).sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 20.sp,
        lineHeight = 28.sp,
        letterSpacing = 0.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
        letterSpacing = 0.1.sp,
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.1.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 16.sp,
        lineHeight = 24.sp,
        letterSpacing = 0.15.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.15.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 12.sp,
        lineHeight = 18.sp,
        letterSpacing = 0.2.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.1.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.2.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 14.sp,
        letterSpacing = 0.25.sp,
    ),
)

val OhvMonoTelemetryStyle = TextStyle(
    fontFamily = FontFamily.Monospace,
    fontWeight = FontWeight.Medium,
    fontSize = 11.sp,
    lineHeight = 16.sp,
    letterSpacing = 0.sp,
)

@Composable
fun isOhvDarkTheme(themePreference: ThemePreference): Boolean = when (themePreference) {
    ThemePreference.SYSTEM -> isSystemInDarkTheme()
    ThemePreference.LIGHT -> false
    ThemePreference.DARK -> true
}

@Composable
fun OhvM3eTheme(
    themePreference: ThemePreference = ThemePreference.SYSTEM,
    content: @Composable () -> Unit,
) {
    val darkTheme = isOhvDarkTheme(themePreference)

    val colorScheme = if (darkTheme) OhvDarkColorScheme else OhvLightColorScheme
    val semanticColors = if (darkTheme) OhvDarkSemanticColors else OhvLightSemanticColors

    CompositionLocalProvider(LocalOhvSemanticColors provides semanticColors) {
        MaterialTheme(
            colorScheme = colorScheme,
            shapes = OhvM3eShapes,
            typography = OhvM3eTypography,
            content = content,
        )
    }
}
