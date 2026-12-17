package dev.openhinovoice

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color as AndroidColor
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.AutoFixHigh
import androidx.compose.material.icons.rounded.Book
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.SideEffect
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
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import dev.openhinovoice.data.HistoryEntry
import dev.openhinovoice.data.LexiconEntry
import dev.openhinovoice.data.OhvHistoryStore
import dev.openhinovoice.data.OhvPreferences
import dev.openhinovoice.data.OhvSettings
import dev.openhinovoice.model.HaasModelManager
import dev.openhinovoice.ui.screens.AiFormatScreen
import dev.openhinovoice.ui.screens.HistoryScreen
import dev.openhinovoice.ui.screens.HomeScreen
import dev.openhinovoice.ui.screens.LexiconScreen
import dev.openhinovoice.ui.screens.ModelHubScreen
import dev.openhinovoice.ui.screens.SettingsScreen
import dev.openhinovoice.ui.screens.SetupScreen
import dev.openhinovoice.ui.theme.OhvM3eTheme
import dev.openhinovoice.ui.theme.ThemePreference
import dev.openhinovoice.ui.theme.isOhvDarkTheme

private enum class OhvDestination(
    val label: String,
    val icon: ImageVector,
) {
    HOME("ホーム", Icons.Rounded.Home),
    HISTORY("履歴", Icons.Rounded.History),
    AI_FORMAT("AI整形", Icons.Rounded.AutoFixHigh),
    LEXICON("辞書", Icons.Rounded.Book),
    SETTINGS("設定", Icons.Rounded.Settings),
}

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            OpenHinoVoiceApp(
                onSyncSystemBars = { darkTheme ->
                    enableEdgeToEdge(
                        statusBarStyle = if (darkTheme) {
                            SystemBarStyle.dark(AndroidColor.TRANSPARENT)
                        } else {
                            SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
                        },
                        navigationBarStyle = if (darkTheme) {
                            SystemBarStyle.dark(AndroidColor.TRANSPARENT)
                        } else {
                            SystemBarStyle.light(AndroidColor.TRANSPARENT, AndroidColor.TRANSPARENT)
                        },
                    )
                },
            )
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun OpenHinoVoiceApp(
    onSyncSystemBars: (Boolean) -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    val preferences = remember(context) { OhvPreferences(context.applicationContext) }
    val historyStore = remember(context) { OhvHistoryStore(context.applicationContext) }
    val modelManager = remember(context) { HaasModelManager(context.applicationContext) }

    var settings by remember { mutableStateOf(preferences.loadSettings()) }
    var lexicon by remember { mutableStateOf(preferences.loadLexicon()) }
    var history by remember { mutableStateOf(historyStore.loadAll()) }
    var selectedTab by rememberSaveable { mutableStateOf(OhvDestination.HOME) }
    var showModelHub by rememberSaveable { mutableStateOf(false) }
    var showSetupGuide by rememberSaveable { mutableStateOf(false) }

    var hasMicPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(
                context,
                Manifest.permission.RECORD_AUDIO,
            ) == PackageManager.PERMISSION_GRANTED,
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
                settings = preferences.loadSettings()
                lexicon = preferences.loadLexicon()
                history = historyStore.loadAll()
                modelManager.refreshState()
                resumeTick++
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    BackHandler(enabled = showModelHub || showSetupGuide) {
        showModelHub = false
        showSetupGuide = false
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

    val appendHistory: (HistoryEntry) -> Unit = { entry ->
        history = historyStore.append(entry)
    }

    val deleteHistory: (String) -> Unit = { id ->
        history = historyStore.deleteById(id)
    }

    val clearHistory: () -> Unit = {
        historyStore.clearAll()
        history = emptyList()
    }

    val themePreference = when (settings.themeMode) {
        "light" -> ThemePreference.LIGHT
        "dark" -> ThemePreference.DARK
        else -> ThemePreference.SYSTEM
    }
    val darkTheme = isOhvDarkTheme(themePreference)

    SideEffect {
        onSyncSystemBars(darkTheme)
    }

    OhvM3eTheme(themePreference = themePreference) {
        Scaffold(
            modifier = Modifier.fillMaxSize(),
            containerColor = MaterialTheme.colorScheme.surface,
            contentColor = MaterialTheme.colorScheme.onSurface,
            topBar = {
                if (showModelHub || showSetupGuide) {
                    TopAppBar(
                        title = {
                            Text(
                                text = if (showModelHub) "モデル管理" else "セットアップガイド",
                                fontWeight = FontWeight.Bold,
                            )
                        },
                        navigationIcon = {
                            IconButton(
                                onClick = {
                                    showModelHub = false
                                    showSetupGuide = false
                                },
                            ) {
                                Icon(
                                    imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                                    contentDescription = "戻る",
                                )
                            }
                        },
                        colors = TopAppBarDefaults.topAppBarColors(
                            containerColor = MaterialTheme.colorScheme.surface,
                            titleContentColor = MaterialTheme.colorScheme.onSurface,
                        ),
                    )
                }
            },
            bottomBar = {
                if (!showModelHub && !showSetupGuide) {
                    Column {
                        HorizontalDivider(
                            thickness = 1.dp,
                            color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.45f),
                        )
                        NavigationBar(
                            containerColor = MaterialTheme.colorScheme.surfaceContainerLow,
                            tonalElevation = 0.dp,
                        ) {
                            OhvDestination.entries.forEach { destination ->
                                val selected = selectedTab == destination
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = { selectedTab = destination },
                                    icon = {
                                        Icon(
                                            imageVector = destination.icon,
                                            contentDescription = destination.label,
                                        )
                                    },
                                    label = {
                                        Text(
                                            text = destination.label,
                                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                        )
                                    },
                                    colors = NavigationBarItemDefaults.colors(
                                        selectedIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
                                        selectedTextColor = MaterialTheme.colorScheme.primary,
                                        indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                                        unselectedIconColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                        unselectedTextColor = MaterialTheme.colorScheme.onSurfaceVariant,
                                    ),
                                )
                            }
                        }
                    }
                }
            },
        ) { innerPadding ->
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
            ) {
                if (showModelHub) {
                    ModelHubScreen(
                        modelManager = modelManager,
                        modelState = modelState,
                    )
                } else if (showSetupGuide) {
                    SetupScreen(
                        hasMicPermission = hasMicPermission,
                        modelState = modelState,
                        resumeTick = resumeTick,
                        onRequestMicPermission = {
                            micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                        },
                        onOpenModelTab = {
                            showSetupGuide = false
                            showModelHub = true
                        },
                    )
                } else {
                    Crossfade(
                        targetState = selectedTab,
                        animationSpec = tween(durationMillis = 180),
                        label = "ohv_tab_crossfade",
                    ) { destination ->
                        when (destination) {
                            OhvDestination.HOME -> HomeScreen(
                                settings = settings,
                                lexicon = lexicon,
                                history = history,
                                hasMicPermission = hasMicPermission,
                                isDarkTheme = darkTheme,
                                modelManager = modelManager,
                                modelState = modelState,
                                resumeTick = resumeTick,
                                onToggleTheme = {
                                    val next = if (darkTheme) "light" else "dark"
                                    updateSettings(settings.copy(themeMode = next))
                                },
                                onRequestMicPermission = {
                                    micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
                                },
                                onRecordHistory = appendHistory,
                                onOpenModelHub = { showModelHub = true },
                                onOpenAiFormat = { selectedTab = OhvDestination.AI_FORMAT },
                                onOpenLexicon = { selectedTab = OhvDestination.LEXICON },
                                onOpenHistory = { selectedTab = OhvDestination.HISTORY },
                            )

                            OhvDestination.HISTORY -> HistoryScreen(
                                entries = history,
                                onDeleteEntry = deleteHistory,
                                onClearAll = clearHistory,
                            )

                            OhvDestination.AI_FORMAT -> AiFormatScreen(
                                settings = settings,
                                onUpdateSettings = updateSettings,
                            )

                            OhvDestination.LEXICON -> LexiconScreen(
                                entries = lexicon,
                                onSaveEntries = updateLexicon,
                            )

                            OhvDestination.SETTINGS -> SettingsScreen(
                                settings = settings,
                                modelState = modelState,
                                onUpdateSettings = updateSettings,
                                onOpenModelHub = { showModelHub = true },
                                onOpenSetupGuide = { showSetupGuide = true },
                            )
                        }
                    }
                }
            }
        }
    }
}
