# OpenHinoVoice

[日本語](README.md)

Japanese voice input for Windows. Press a key, speak, and press Enter to insert what you said into whichever app you are using.

Speech recognition runs entirely on your PC, so your audio never leaves the machine. You can also let an AI clean up fillers (such as "えーと") and punctuation after transcription, or skip AI cleanup altogether.

## What it does

One hotkey starts recording, and Enter transcribes and pastes the result. Pressing Enter once inserts the AI-cleaned text; pressing Enter again without waiting pastes the raw transcript immediately.

While recording, a small Hinomaru-style pill appears near the top of the screen with bars that react to your voice so you can see it is listening. A live caption band shows in-progress words and each settled phrase as it is recognized, while the target input field only receives the final text. Speech is segmented and recognized utterance by utterance, and if recognition falls behind recording, Enter waits for any remaining segments to finish.

If you select text before pressing the recording hotkey, OpenHinoVoice enters Edit mode: speak an instruction such as "make it polite" or "turn into bullet points", and the selected text is rewritten without needing a separate shortcut. You can also build a custom dictionary of proper nouns and domain terms for recognition hints, AI cleanup, and exact replacements. AI cleanup can use the target app's name as context; it reads selected text only when Edit mode is enabled and never reads the rest of the screen or surrounding text.

While idle, the app waits for key notifications to keep background CPU wakeups low. You can optionally keep the recognition engine loaded for a set time to skip model reloads between back-to-back dictations (off by default to minimize idle memory usage). Every recognized transcript is saved to an encrypted short-term recovery history so you can copy or re-paste it if pasting fails. Configurable sound effects on start and paste, microphone selection, and local WAV file transcription are also built in.

## Installation

Setup takes about five minutes and requires no administrator rights.

### 1. Install speech.cpp

OpenHinoVoice uses [speech.cpp](https://github.com/nyosegawa/speech.cpp) for local speech recognition. Open PowerShell from the Start menu and run:

```powershell
irm https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.ps1 | iex
```

### 2. Download OpenHinoVoice

Download `openhinovoice.exe` from the [latest release](https://github.com/iiinno/OpenHinoVoice/releases/latest) and place it anywhere you like, such as `%LOCALAPPDATA%\Programs\OpenHinoVoice`.

Double-click the executable to launch it. If Windows SmartScreen displays "Windows protected your PC", click "More info" and then "Run anyway". Unsigned apps can trigger this warning on first launch.

**The published executable is not code signed.** The product name and version shown in Windows file properties identify the build, not a digital signature proving publisher identity. Verify the download source before running it.

Each release also includes `LICENSE`, `THIRD_PARTY_LICENSES.txt`, and `SHA256SUMS.txt`. To verify the downloaded file's integrity, run `Get-FileHash .\openhinovoice.exe -Algorithm SHA256` in PowerShell and compare the output against `SHA256SUMS.txt`. A matching hash alone does not verify publisher identity.

Once running, an icon appears in the notification area near the clock. If you do not see it, click the "^" button next to the clock.

### 3. Configure

Right-click the tray icon and choose 設定 (Settings).

1. On 入力 (Input), set your recording hotkey (F8 by default). Enable start at sign-in if you want it to launch automatically
2. To clean up transcripts with AI, choose a provider on AI. ChatGPT Plus and Pro subscribers can pick the ChatGPT plan, click "Continue with ChatGPT", and sign in through the browser
3. Click 接続テスト (Connection test) to confirm the sample sentence formats cleanly
4. Click 保存 (Save)

### 4. Try it

Open Notepad, press the recording hotkey, speak, and press Enter. On the first run, downloading the recognition model (about 0.35 GB) takes roughly a minute.

### Let an AI install it

If you use a coding AI such as Claude Code or Codex, [AGENTS.md](AGENTS.md) provides step-by-step setup instructions. Pass it this prompt:

```text
Follow AGENTS.md in https://github.com/iiinno/OpenHinoVoice to install OpenHinoVoice on this Windows PC.
```

The AI only installs and launches the app. Enter API keys and sign in to ChatGPT yourself in the settings window.

## Usage

| Key | Action |
|---|---|
| Recording hotkey (F8 by default) | Start recording |
| Enter (once) | Stop, transcribe, and paste the cleaned-up text |
| Enter (again) | Paste the raw transcript without waiting for AI cleanup |
| Esc | Cancel recording without pasting anything |

Text is pasted through the clipboard and the previous clipboard contents are restored afterward. Enter is not sent after pasting, so messages will not be submitted accidentally in chat apps.

To trigger recording from a mouse button, bind a key combination such as `Ctrl+Alt+J` to the button in your mouse software (for example, Logi Options+) and assign the same combination as the recording hotkey in Settings.

### Settings pages

| Page | Contents |
|---|---|
| はじめに (Getting Started) | speech.cpp and model status/download progress, 10-second mic test, recording walkthrough |
| ホーム (Home) | Today's and this week's character counts, recent history, engine/provider/offline status |
| 入力 (Input) | Recording hotkey, max recording duration, engine retention time, auto-start, sound effects |
| 表示 (Display) | Live caption on/off, interim text, caption band position, colors |
| 認識 (Recognition) | Model download/cancel, microphone selection and level test, vocabulary hints, term dictionary, WAV transcription |
| AI | Provider presets, API key, model, Fast mode, cleanup timeout, formatting instructions, offline mode, connection test |
| Edit | Edit mode on/off, extra rewrite instructions, app compatibility table |
| 履歴と再入力 (History & Re-paste) | Short-term recovery history, copy text, re-paste into another window, delete or pause history |
| 情報 (About) | Version, performance metrics, licenses, settings file location |

Saved settings apply within about a second without restarting the app, while per-recording settings such as the recognition model take effect on the next recording. Closing the window with unsaved changes prompts for confirmation. Microphone test audio is never saved or transmitted.

### Recovery history, dictionary, and WAV transcription

Recognized transcripts are saved to a short-term recovery history before AI cleanup or pasting. This is separate from the optional AI formatting log and is enabled by default. Entries are encrypted with Windows user-scoped protection, retain up to 200 items or 16 MiB, and can be viewed, copied, cleared, or paused from 履歴と再入力 (History & Re-paste).

When you click "貼り直す（3秒）" (Re-paste in 3 s), switch to the target app and focus its input field within three seconds. If you miss the window, the entry stays in history so you can retry. Because Windows accepting a keystroke does not guarantee that every app inserted the text, verify that the text appeared in the target field.

In the term dictionary, canonical spellings serve as hints for recognition and AI cleanup, whereas exact-replacement aliases are always substituted verbatim even without AI cleanup. For words whose meaning depends on context, leave exact replacement unset and provide AI instructions instead.

File transcription supports WAV files (PCM16 or 32-bit float) up to 128 MiB and 60 minutes. Conversion from other audio formats is not included.

### AI providers

| Provider | Best for |
|---|---|
| ChatGPT plan | ChatGPT Plus or Pro subscribers (no extra cost; uses your plan) |
| OpenCode Go | OpenCode Go subscribers (`deepseek-v4.1-flash` by default) |
| OpenAI API key | OpenAI API users (`gpt-6-luna` by default) |
| Anthropic (Claude) | Anthropic API users (`claude-haiku-5-5` by default) |
| Google Gemini | Gemini API key holders, via the OpenAI-compatible endpoint |
| OpenRouter | Using multiple models with one key |
| Groq | Fast inference API |
| Local LLM | Any OpenAI-compatible engine running on this PC (speech and text stay local) |
| Other | Any service offering an OpenAI-compatible API |

The Local LLM preset works with any local engine exposing `/v1/chat/completions`. Enter its base URL (for example, `http://127.0.0.1:8080/v1`); models are fetched from `/v1/models` when available or entered manually otherwise. Starting a recording sends a lightweight warmup request so the model is already loaded when you press Enter. Because each engine disables reasoning differently, you can pass custom JSON in `extra_body` on the AI page (presets are available from a button in Settings, such as `{"reasoning_effort": "minimal"}` for OpenAI-style servers or `{"chat_template_kwargs": {"enable_thinking": false}}` for llama.cpp).

### Edit mode

Select text, press the usual recording hotkey, speak your instruction, and press Enter to rewrite the selection. When nothing is selected, recording behaves normally.

Selected text is read solely through Windows UI Automation (TextPattern), so no key events are sent and the clipboard is untouched. In apps where the selection cannot be read, a short notice appears and OpenHinoVoice falls back to normal voice input. Selections longer than 6000 characters are not edited, and both the original and rewritten texts are saved in the recovery history. Turning Edit mode off skips the selection check completely.

You can test whether an app exposes its selection by running `cargo run --release --example uia_probe` while selecting text. Verified results will be added to the table below.

| App | Selection read (verified on device) |
|---|---|
| Notepad | Pending |
| Word | Pending |
| Edge / Chrome input fields | Pending |
| VS Code | Pending |
| Slack | Pending |
| Teams | Pending |
| Windows Terminal | Pending |

### Offline mode

Enabling offline mode on the AI page blocks all outbound network traffic: only localhost formatting endpoints are accepted, ChatGPT tokens are not refreshed, and if the recognition model has not been downloaded yet, the app prompts you at startup to download it once while online (it never downloads models automatically). Paired with a local LLM, the entire workflow from recording to formatted paste runs completely offline.

Only the transcribed text is sent to external AI providers; check each provider's terms for how they handle submitted text. ChatGPT sign-in tokens are encrypted with Windows DPAPI and stored locally on your PC.

Note that OpenCode Go's terms describe it as intended for OpenCode and other coding agents. Dictation cleanup falls outside that intended use, so use it at your own discretion.

## Troubleshooting

| Problem | What to check |
|---|---|
| Tray icon is missing | Look under "^" next to the clock, or launch `openhinovoice.exe` again |
| Hotkey does nothing | Another app may already claim the key. Try a combination such as `Ctrl+Alt+J` in Settings |
| "speech.exe" not found | Repeat step 1 of Installation, or set the `speech.exe` path on the 認識 (Recognition) page |
| "生テキストを貼りました" (pasted raw text) | AI cleanup timed out or failed. Run the connection test in Settings to see the cause |

The configuration file is located at `%APPDATA%\OpenHinoVoice\config.toml`.

### Local history for improving formatting quality

Enabling local formatting history on the AI page appends each run as one JSON line to `%APPDATA%\OpenHinoVoice\format-history.jsonl`, recording the raw transcript, AI output (or error), model, prompt used, and elapsed time. When the file exceeds 16 MiB, it rotates to `.previous.jsonl`, keeping one prior generation. This log is strictly for manual comparison and tuning; the AI does not train on it automatically.

Because the log is stored in plain text on disk and dictation may contain personal information, it is off by default. Review its contents before sharing. Disabling the setting does not delete existing logs; remove both `format-history.jsonl` and `format-history.previous.jsonl` manually to clear them.

## Build from source

If you have a Rust toolchain installed, you can build from source:

```powershell
cargo build --release
```

The built binary is `target\release\openhinovoice.exe`.

Run `pwsh -NoProfile -File scripts/verify.ps1 -Mode Fast` during development and `-Mode Full` before integration. The script isolates app data and saves JSON results and logs; Full runs formatting checks, clippy, normal tests, and a release build. See the [verification guide](docs/verification.md) for manual device tests. Tests requiring a live microphone or API are marked `#[ignore]` and only run when selected by name.

Windows CI runs the same Full workflow and archives its logs. Release tags (such as `v0.1.0`) must match `version` in `Cargo.toml`. The Windows executable embeds `FileVersion` and `ProductVersion` from that Cargo version and sets `ProductName` to `OpenHinoVoice`. Existing releases are never overwritten.

| Test | Purpose |
|---|---|
| `tests/asr_integration.rs` | Transcribes a WAV file with speech.cpp |
| `tests/audio_integration.rs` | Records 2 seconds from a microphone |
| `tests/format_live.rs` | Sends text to the configured live AI provider for cleanup |
| `tests/overlay_preview.rs` | Cycles through all recording overlay states |
| `src/app/core_e2e.rs` | Verifies cross-process text insertion, cancellation, and clipboard restoration in Actions |

## Special thanks

OpenHinoVoice is built on the following open-source projects and models. Thank you to their authors and contributors.

| Project | Author & License | Role |
|---|---|---|
| [speech.cpp](https://github.com/nyosegawa/speech.cpp) | nyosegawa (MIT) | Fast, fully local speech recognition |
| [Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | Third Intelligence (Apache-2.0) | Fast, accurate Japanese speech recognition model |
| [Haas-ja-v1.0 GGUF](https://huggingface.co/sakasegawa/Haas-ja-v1.0-GGUF) | sakasegawa (Apache-2.0) | GGUF model files for speech.cpp |
| [earshot](https://github.com/Leonxlnx/earshot) | Leon Lin (MIT) | Code-synthesized sound effects |
| [egui](https://github.com/emilk/egui) | Emil Ernerfeldt and contributors (MIT / Apache-2.0) | Settings window UI |

All other bundled libraries and their licenses are listed in [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt).

## Rights and terms

- OpenHinoVoice is a personal project and is not affiliated with or endorsed by OpenAI, OpenCode, Third Intelligence, or any other company or project named here. ChatGPT is a trademark of OpenAI
- The recognition model and speech.cpp are not included in this repository and are downloaded from their official sources during setup
- The sound effects (`assets/sounds`) were synthesized entirely in code by earshot with no recorded material
- Sign in with ChatGPT follows OpenAI's published flow for open-source apps

## License

[MIT](LICENSE)