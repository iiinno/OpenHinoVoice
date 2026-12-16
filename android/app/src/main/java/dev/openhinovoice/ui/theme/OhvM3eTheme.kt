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
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp

enum class ThemePreference {
    SYSTEM,
    LIGHT,
    DARK,
}

/**
 * Semantic voice-state & waveform colors synced with
 * `crates/ohv-mobile-ffi/tokens/m3e_tokens.json` (`color.semantic`).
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
    idle = Color(0xFF33363D),
    recording = Color(0xFFBC002D),
    recognizing = Color(0xFF596471),
    formatting = Color(0xFF755A2F),
    editing = Color(0xFF7B3F8C),
    warning = Color(0xFFA64A00),
    waveformActive = Color(0xFFBC002D),
    waveformMuted = Color(0xFFC7B5B5),
    livePartialText = Color(0xFF534343),
    committedText = Color(0xFF231919),
)

val OhvDarkSemanticColors = OhvSemanticColors(
    idle = Color(0xFFE7EAF0),
    recording = Color(0xFFFF8094),
    recognizing = Color(0xFFBFC7D2),
    formatting = Color(0xFFE5C18D),
    editing = Color(0xFFDFB8EB),
    warning = Color(0xFFFFBD66),
    waveformActive = Color(0xFFFF8094),
    waveformMuted = Color(0xFF6B5B5B),
    livePartialText = Color(0xFFD7C1C1),
    committedText = Color(0xFFF0DEDE),
)

val LocalOhvSemanticColors = staticCompositionLocalOf { OhvLightSemanticColors }

/**
 * Light M3E color scheme synced 1:1 with `crates/ohv-mobile-ffi/tokens/m3e_tokens.json`
 * (`brandSeed: #BC002D`).
 */
val OhvLightColorScheme = lightColorScheme(
    primary = Color(0xFFBC002D),
    onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFFFDAD9),
    onPrimaryContainer = Color(0xFF40000A),
    secondary = Color(0xFF775657),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFFFDAD9),
    onSecondaryContainer = Color(0xFF2C1516),
    tertiary = Color(0xFF755A2F),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFFFDEA9),
    onTertiaryContainer = Color(0xFF281800),
    error = Color(0xFFBA1A1A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6),
    onErrorContainer = Color(0xFF410002),
    background = Color(0xFFFFF8F7),
    onBackground = Color(0xFF231919),
    surface = Color(0xFFFFF8F7),
    onSurface = Color(0xFF231919),
    surfaceVariant = Color(0xFFF0DEDE),
    onSurfaceVariant = Color(0xFF534343),
    surfaceDim = Color(0xFFE8D6D5),
    surfaceBright = Color(0xFFFFF8F7),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFFFF0F0),
    surfaceContainer = Color(0xFFFCEAE9),
    surfaceContainerHigh = Color(0xFFF6E4E3),
    surfaceContainerHighest = Color(0xFFF0DEDE),
    outline = Color(0xFF857373),
    outlineVariant = Color(0xFFD7C1C1),
    inverseSurface = Color(0xFF382E2E),
    inverseOnSurface = Color(0xFFFFEDEC),
    inversePrimary = Color(0xFFFFB3B4),
    scrim = Color(0xFF000000),
)

/**
 * Dark M3E color scheme synced 1:1 with `crates/ohv-mobile-ffi/tokens/m3e_tokens.json`.
 */
val OhvDarkColorScheme = darkColorScheme(
    primary = Color(0xFFFFB3B4),
    onPrimary = Color(0xFF680016),
    primaryContainer = Color(0xFF920022),
    onPrimaryContainer = Color(0xFFFFDAD9),
    secondary = Color(0xFFE6BDBC),
    onSecondary = Color(0xFF44292A),
    secondaryContainer = Color(0xFF5D3F40),
    onSecondaryContainer = Color(0xFFFFDAD9),
    tertiary = Color(0xFFE5C18D),
    onTertiary = Color(0xFF422C05),
    tertiaryContainer = Color(0xFF5B421A),
    onTertiaryContainer = Color(0xFFFFDEA9),
    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF1A1111),
    onBackground = Color(0xFFF0DEDE),
    surface = Color(0xFF1A1111),
    onSurface = Color(0xFFF0DEDE),
    surfaceVariant = Color(0xFF3D3232),
    onSurfaceVariant = Color(0xFFD7C1C1),
    surfaceDim = Color(0xFF1A1111),
    surfaceBright = Color(0xFF423737),
    surfaceContainerLowest = Color(0xFF140C0C),
    surfaceContainerLow = Color(0xFF231919),
    surfaceContainer = Color(0xFF271D1D),
    surfaceContainerHigh = Color(0xFF322828),
    surfaceContainerHighest = Color(0xFF3D3232),
    outline = Color(0xFFA08C8C),
    outlineVariant = Color(0xFF534343),
    inverseSurface = Color(0xFFF0DEDE),
    inverseOnSurface = Color(0xFF382E2E),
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
 * Component-level shape tokens from `m3e_tokens.json` (`shape.components`).
 */
object OhvComponentShapes {
    val FloatingOverlayPill = CircleShape
    val ImeContainerTop = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
    val ImeVoiceBar = RoundedCornerShape(28.dp)
    val MicFabExpressive = RoundedCornerShape(20.dp)
    val MicFabRecordingMorph = CircleShape
    val CandidateChip = RoundedCornerShape(12.dp)
    val LexiconChip = RoundedCornerShape(8.dp)
    val SettingsCard = RoundedCornerShape(16.dp)
    val ModalSheet = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)
}

/**
 * M3E spring physics tokens synced 1:1 with `m3e_tokens.json` (`motion.springs`).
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
        fontWeight = FontWeight.Medium,
        fontSize = 36.sp,
        lineHeight = 44.sp,
        letterSpacing = 0.em,
    ),
    headlineMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 28.sp,
        lineHeight = 36.sp,
        letterSpacing = 0.em,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 16.sp,
        lineHeight = 24.sp,
        letterSpacing = 0.01.em,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 16.sp,
        lineHeight = 24.sp,
        letterSpacing = 0.015.em,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.015.em,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 14.sp,
        lineHeight = 20.sp,
        letterSpacing = 0.01.em,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        letterSpacing = 0.02.em,
    ),
)

val OhvMonoTelemetryStyle = TextStyle(
    fontFamily = FontFamily.Monospace,
    fontWeight = FontWeight.Medium,
    fontSize = 12.sp,
    lineHeight = 16.sp,
    letterSpacing = 0.em,
)

@Composable
fun OhvM3eTheme(
    themePreference: ThemePreference = ThemePreference.SYSTEM,
    content: @Composable () -> Unit,
) {
    val darkTheme = when (themePreference) {
        ThemePreference.SYSTEM -> isSystemInDarkTheme()
        ThemePreference.LIGHT -> false
        ThemePreference.DARK -> true
    }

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
