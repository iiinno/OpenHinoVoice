package dev.openhinovoice

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Book
import androidx.compose.material.icons.rounded.Checklist
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.Icon
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.openhinovoice.data.LexiconEntry
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.data.OhvSettings
import dev.openhinovoice.model.HaasModelManager
import dev.openhinovoice.ui.screens.LexiconScreen
import dev.openhinovoice.ui.screens.ModelHubScreen
import dev.openhinovoice.ui.screens.SettingsScreen
import dev.openhinovoice.ui.screens.SetupScreen
import dev.openhinovoice.ui.theme.OhvM3eTheme
import dev.openhinovoice.ui.theme.ThemePreference

private enum class OhvDestination(
    val label: String,
    val icon: ImageVector,
) {
    SETUP("セットアップ", Icons.Rounded.Checklist),
    MODEL("モデル", Icons.Rounded.Memory),
    LEXICON("辞書", Icons.Rounded.Book),
    SETTINGS("設定", Icons.Rounded.Settings),
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            OpenHinoVoiceApp()
        }
    }
}

@Composable
private fun OpenHinoVoiceApp() {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    val preferences = remember(context) { OhvPreferences(context.applicationContext) }
    val modelManager = remember(context) { HaasModelManager(context.applicationContext) }

    var settings by remember { mutableStateOf(preferences.loadSettings()) }
    var lexicon by remember { mutableStateOf(preferences.loadLexicon()) }
    var selectedTab by rememberSaveable { mutableStateOf(OhvDestination.SETUP) }
    var hasMicPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO,
            ) == PackageManager.PERMISSION_GRANTED
        )
    }
    var resumeTick by remember { mutableIntStateOf(0) }

    val micPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        hasMicPermission = granted
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                hasMicPermission = ContextCompat.checkSelfPermission(
                    context,
                    Manifest.permission.RECORD_AUDIO,
                ) == PackageManager.PERMISSION_GRANTED
                modelManager.refreshState()
                resumeTick++
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    val modelState by modelManager.state.collectAsState()

    val updateSettings: (OhvSettings) -> Unit = { updated ->
        settings = updated
        preferences.saveSettings(updated)
    }

    val updateLexicon: (List<LexiconEntry>) -> Unit = { updated ->
        lexicon = updated
        preferences.saveLexicon(updated)
    }

    val themePreference = when (settings.themeMode) {
        "light" -> ThemePreference.LIGHT
        "dark" -> ThemePreference.DARK
        else -> ThemePreference.SYSTEM
    }

    OhvM3eTheme(themePreference = themePreference) {
        Scaffold(
            modifier = Modifier.fillMaxSize(),
            bottomBar = {
                NavigationBar {
                    OhvDestination.entries.forEach { destination ->
                        NavigationBarItem(
                            selected = selectedTab == destination,
                            onClick = { selectedTab = destination },
                            icon = {
                                Icon(
                                    imageVector = destination.icon,
                                    contentDescription = destination.label,
                                )
                            },
                            label = { Text(destination.label) },
                        )
                    }
                }
            },
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
            ) {
                Crossfade(
                    targetState = selectedTab,
                    animationSpec = tween(durationMillis = 220),
                    label = "ohv_tab_crossfade",
                ) { destination ->
                    when (destination) {
                        OhvDestination.SETUP -> SetupScreen(
                            hasMicPermission = hasMicPermission,
                            modelState = modelState,
                            resumeTick = resumeTick,
                            onRequestMicPermission = {
                                micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                            },
                            onOpenModelTab = { selectedTab = OhvDestination.MODEL },
                        )

                        OhvDestination.MODEL -> ModelHubScreen(
                            modelManager = modelManager,
                            modelState = modelState,
                        )

                        OhvDestination.LEXICON -> LexiconScreen(
                            entries = lexicon,
                            onSaveEntries = updateLexicon,
                        )

                        OhvDestination.SETTINGS -> SettingsScreen(
                            settings = settings,
                            onUpdateSettings = updateSettings,
                        )
                    }
                }
            }
        }
    }
}
