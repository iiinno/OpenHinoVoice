# OpenHinoVoice v1.0 開発思想・機能設計書

**対象ブランチ**: `feat/v1-major-update`  
**最終更新**: 2026-12-16  

---

## 1. 開発思想（Philosophy）

OpenHinoVoice は、**「音声がクラウドに出ず、思考の速度を止めない、純 Rust 製のデスクトップ常駐型・日本語音声入力アプリ」** を目指して設計されている。

### 1.1 プライバシーと完全ローカル実行
- 音声キャプチャ（16 kHz モノラル PCM）から音声区間検出（VAD）・音声認識（ASR）までをすべてローカル端末内のインプロセスで完結させる。
- 音声データを外部サーバーへ送信しない。外部 LLM による文章整形はオプトインであり、未設定またはオフライン時でもローカル Tier-0 整形だけで実用になる。

### 1.2 特定環境・特定サービスを前提にしない汎用設計
- **キーボード・入力環境の多様性**: 60% キーボードなどファンクションキー（`F8` 等）を持たない環境を前提とし、任意のキー／修飾キーの組み合わせ（`Home`、`Ctrl+Space` 等）を自由録音で割り当てられる。
- **OS・デスクトップ環境への適応**: Linux Wayland（KDE Plasma 6 等）と Windows の双方で、外部 CLI ツール（`ydotool` / `wtype` 等）や特権権限に依存せず、OS 標準プロトコル（XDG Portal / KGlobalAccel / StatusNotifierItem / Win32 API）で完結する。
- **AI 接続先の汎用性**: 特定サービスのプリセットを押し付けず、標準プロトコル（OpenAI 互換 API、Anthropic API、ChatGPT OAuth2 PKCE）と接続先からのモデル自動検出（`/models`）によってあらゆるエンドポイント（ローカル LLM / Magpie / 各種クラウド）へ接続できる。

### 1.3 「説明」ではなく「伝える」UI / UX（Material 3 Expressive）
- **WebView ゼロ**: Electron / Tauri / WebView2 は一切使わず、GPU アクセラレーションされたネイティブ Rust **GPUI + Material 3 Expressive（M3E）** で描画する。
- **視覚的階層と潔さ**: アイコン・状態バッジ・スプリングモーションで直感的に伝え、自明な冗長説明を省く。オブジェクトの重要度に応じてコントラスト・余白・タイポグラフィを明確に区別する。
- **非侵害のフィードバック**: スナックバー等の通知は一定時間で自動消去し、ユーザー操作を妨げない。

---

## 2. 非妥協の設計制約（Non-Negotiable Constraints）

| 項目 | 方針 | 理由 |
| :--- | :--- | :--- |
| **UI 基盤** | **純ネイティブ GPUI + M3E**（WebView 不使用） | 低メモリ・高フレームレート・透過オーバーレイの即時起動 |
| **録音操作** | **トグル＋確定方式**（Push-to-Talk 不可） | 長時間発話でも指が疲れず、発話中に画面や原稿を確認できる |
| **ローカル LLM** | **`llama-server` 子プロセス不使用** | 起動遅延・RSS 肥大・HTTP ループバック障害源を排除し、Tier-0 純 Rust 整形（`< 0.1 ms`）へ統一 |
| **単一インスタンス** | **Unix ドメインソケット排他制御** | 二重起動によるマイク・ホットキー競合を防止し、既存ウィンドウを前面化する |
| **アプリ常駐** | **`QuitMode::Explicit` + システムトレイ** | メインウィンドウを閉じても裏で常駐し、どこからでも即座に音声入力できる |

---

## 3. システムアーキテクチャ（マルチクレート構成）

Platform 非依存のコアロジック、純 Rust 推論・整形エンジン、GPUI UI、OS 統合層を Cargo Workspace で厳格に分離している。

```text
crates/
├── ohv-core             # OS/UI非依存の型定義、リングバッファ、テレメトリ(StageTimer)、Pipeline Trait
├── ohv-haas-ternary     # 純Rust 1.58-bit三値量子化ASRエンジン (T-MAC 32x3 LUT + AVX2 / NEON)
├── ohv-speech-ffi       # speech.cpp v0.18.1 インプロセス C-FFI ラッパ
├── ohv-format-fast      # <0.1ms 純Rust Tier-0 日本語整形（フィラー除去・句読点・辞書置換）
├── ohv-m3e-theme        # Material 3 Expressive カラートークン（日の丸/ライト/ダーク）・スプリング物理
├── ohv-ui-app           # 設定・ダッシュボード・モデル管理・AI編集・履歴画面 (GPUI)
├── ohv-ui-overlay       # 常時最前面ピル型HUD（波形・リアルタイム途中字幕・状態バッジ）
├── ohv-desktop          # デスクトップ実行バイナリ（音声入力・D-Busトレイ・Portal貼付・常駐制御）
├── ohv-win-io           # Windows向け低遅延WASAPI・フック・UIA・SendInput実装
├── ohv-mobile-ffi       # Android向け UniFFI / C-ABI ブリッジ
├── ohv-e2e-harness      # E2E パイプライン検証ハーネス
└── ohv-tear-tests       # モデルベース / プロパティベーステスト (MBT + PBT)
```

---

## 4. 機能設計

### 4.1 デスクトップライフサイクルと常駐設計（`ohv-desktop`）
1. **単一インスタンス起動（`single_instance.rs`）**
   - `$XDG_RUNTIME_DIR/openhinovoice-v1.sock` を監視し、2 つ目のプロセス起動（ランチャー再クリック等）を検知すると既存インスタンスへ `SHOW` を送信して即座に終了する。
   - `--background` フラグ付き起動時（OS ログイン時自動起動 `~/.config/autostart/openhinovoice.desktop`）はメインウィンドウを開かず、トレイ常駐のみを開始する。
2. **システムトレイ常駐（`tray.rs`）**
   - 純 Rust `zbus 5` により `org.kde.StatusNotifierItem`（`/StatusNotifierItem`）および `com.canonical.dbusmenu`（`/MenuBar`）を直接実装し、公式 SVG アイコン（Hinomaru H-Wave）を表示する。
   - GPUI に `QuitMode::Explicit` を設定することで、設定ウィンドウを閉じてもアプリは終了せずトレイに常駐し続ける。完全終了はトレイメニューの「終了」または `Ctrl+Q` のみで行う。

### 4.2 グローバルショートカットと動的録音キー（`global_hotkey.rs`）
- **常時待機キー（`toggle_recording`）**: `zbus` の永続セッション D-Bus 接続から KDE `org.kde.kglobalaccel`（Plasma 6 `setShortcutKeys` / `setForeignShortcutKeys` および Plasma 5 フォールバック）へ登録し、`/component/openhinovoice` の `globalShortcutPressed` シグナルをパイプバッファリングなし（`< 1 ms`）で直接受信する。
- **録音中限定キー（`finish_recording` / `cancel_recording`）**:
  - 録音開始と同時に `Enter`（確定・自動貼り付け）および `Escape`（録音中止）を動的に `KGlobalAccel` へバインドする。
  - 確定・中止・最大録音時間到達・アプリ終了の瞬間に即座にアンバインドするため、通常時の `Enter` / `Escape` 入力を一切妨害しない。
- **キー操作一覧**:
  - **開始キー**（設定値、例: `Home`）: 録音開始／録音中なら確定
  - **`Enter`**: 録音確定 → 認識 → 整形 → 自動貼り付け
  - **`Escape`**: 録音キャンセル（音声破棄・貼り付けなし）
  - **`Ctrl+Q`**（ウィンドウ内）: アプリ完全終了

### 4.3 音声キャプチャ・VAD・リアルタイム途中字幕（`audio_capture.rs`, `session.rs`）
- **マルチフォーマット対応キャプチャ**: PipeWire / ALSA の `f32` / `i16` / `i32`（`s32le`）に対応し、16 kHz モノラル PCM へ変換してリングバッファへ供給する。
- **直感的な VAD 感度**: スライダーはクリックで任意位置へ移動でき、右へ上げるほど感度が上がる直感的なスケーリングを採用。
- **ストリーミング部分推論（`partial_caption`）**:
  - 録音開始後 `0.75 s` 以上・前回推論から `0.5 s` 以上経過かつ `~900 ms` 間隔で直近最大 10 秒の PCM スナップショットを切り出し、`ohv-haas-ternary` で途中結果を生成してオーバーレイとホーム画面へ逐次配信する。

### 4.4 推論エンジン（`ohv-haas-ternary` / `asr_worker.rs`）
- **純 Rust 1.58-bit 三値量子化エンジン**: `Haas-ja-v1.0-Ternary`（base-3 5-trits/byte）を T-MAC 32×3 nibble-LUT + AVX2/FMA（ARM 環境では NEON）で推論する。
  - 短文（7.44 s）: `431.2 ms`（RTF `0.058×`、初期スカラー比 `34.5×` 高速化）
  - 長文（18.96 s）: `1,210.3 ms`（RTF `0.064×`、初期スカラー比 `31.0×` 高速化）
  - PyTorch CPU と **100.0% ビット一致**、モデル読込 `382.1 ms`、メモリフットプリント約 `166 MiB`（mmap）。
- **モデル自動解放（`keep_worker_minutes`）**: `0` の場合は認識完了直後にメモリから解放し、`N > 0` の場合は最終利用から `N` 分間メモリに保持して連続発話のロード時間をゼロにする。

### 4.5 テキスト整形・AI 編集（`ohv-format-fast`, `ai_formatter.rs`, `chatgpt_auth.rs`）
- **Tier-0 高速整形（`ohv-format-fast`）**: 全発話に対して `< 0.1 ms` でフィラー除去・句読点補正・ユーザー辞書置換をインプロセス実行する。
- **汎用 AI 整形プロバイダ**:
  - **OpenAI 互換（ローカル / クラウド共通）**: 任意の `base_url` / `api_key` を指定でき、設定時に `/models` からモデル候補を自動取得する（ローカル Magpie `http://127.0.0.1:3425/v1` 等にも対応）。
  - **Anthropic**: Claude API へ直接接続し、モデル一覧も取得可能。
  - **ChatGPT ログイン**: OAuth2 PKCE フローによるブラウザ認証に対応し、Fast モードが ChatGPT 専用オプションであることを UI 上に明示する。
- **Voice Edit とログの分離**: 音声による選択テキスト書き換え（Edit モード）の設定と、文字起こし・利用ログ設定を機能別に独立カードとして分離している。

### 4.6 ライブオーバーレイ HUD（`ohv-ui-overlay`）
- **Wayland LayerShell 最前面表示**: `Layer::Overlay`・`KeyboardInteractivity::None` によりフォーカスを奪わずに画面上端（`top`）または下端（`bottom`）へ表示する。
- **HUD スタイル（`hud_style`）**: `standard` / `compact` / `minimal` / `off` により高さ・幅・テキスト密度を即時切り替える。
- **音声連動波形と効果音（`sound.rs`）**: 60 fps スプリング物理で RMS 波形を描画し、`pw-play` / `paplay` / `aplay` 経由で開始・確定・キャンセル・エラー・起動時の効果音を再生する。

### 4.7 クリップボードとネイティブ自動貼り付け（`clipboard.rs`, `wayland_paste.rs`）
- **Wayland クリップボード**: `wl-copy` → KDE Klipper D-Bus（`qdbus6` / `qdbus`）→ GPUI クリップボード書き込みの多段で確実にコピーする。
- **XDG RemoteDesktop Portal 自動貼り付け（`wayland_paste.rs`）**:
  - Wayland 環境では `org.freedesktop.portal.RemoteDesktop` v2 を最優先で使用し、フォーカス中のアプリへ `Ctrl+V`（evdev keycode `29` + `47`）を直接送信する。
  - `persist_mode = 2` により取得した `restore_token` を `~/.config/openhinovoice/portal_restore_token`（`0600`）に永続化し、2 回目以降はシステムダイアログなしでサイレント復元する。
- **貼り付け失敗時リカバリ（`recovery_history`）**: 自動貼り付けに失敗した場合は `~/.local/share/openhinovoice/recovery_last.txt` へ退避保存し、テキスト消失を防ぐ。

---

## 5. UI 画面構成（`ohv-ui-app`）

| 画面 | 主な役割 |
| :--- | :--- |
| **ホーム（Dashboard）** | 音声入力の開始/停止トグル、選択中の ASR モデル表示、直近の文字起こし結果、マイク入力レベル、入力統計 |
| **表示（Display）** | テーマ（Light / Dark）、ライブ字幕 On/Off、途中字幕 On/Off、表示位置（画面上端 / 画面下端）、HUD スタイル |
| **モデル（Models）** | 音声認識モデルの一覧・ダウンロード進捗・切り替え |
| **AI 編集（AI Edit）** | AI 整形の有効/無効、プロバイダ選択（OpenAI互換 / Anthropic / ChatGPT）、`/models` 自動取得、Voice Edit 設定、ログ保存設定 |
| **履歴（History）** | 過去の認識・整形結果の閲覧、ワンクリックコピー、履歴クリア |
| **設定（Settings）** | 録音キー自由設定、マイク選択、VAD 感度調整、モデル保持時間、効果音セット・音量・起動音 |

---

## 6. 永続化ファイル・ログ仕様

| 種別 | パス | 用途 |
| :--- | :--- | :--- |
| **アプリ設定** | `~/.config/openhinovoice/config.toml` | モデル・ホットキー・VAD・表示・AI 整形・ログ設定の永続化 |
| **Portal トークン** | `~/.config/openhinovoice/portal_restore_token` | Wayland RemoteDesktop 自動貼り付け許可のサイレント復元トークン |
| **ChatGPT 認証** | `~/.config/openhinovoice/chatgpt.json` | OAuth2 PKCE トークンおよびアカウント状態 |
| **UI 履歴** | `~/.local/share/openhinovoice/history.json` | 画面表示用の文字起こし履歴 |
| **構造化文字起こしログ** | `~/.local/share/openhinovoice/transcripts.jsonl` | `format.save_history = true` 時に生テキスト・整形結果・レイテンシを追記 |
| **利用イベントログ** | `~/.local/share/openhinovoice/usage.log` | `format.usage_log = true` 時に開始・キャンセル・確定イベントを追記 |
| **貼付失敗リカバリ** | `~/.local/share/openhinovoice/recovery_last.txt` | `recovery_history = true` かつ自動貼付失敗時の直近テキスト退避 |
| **自動起動定義** | `~/.config/autostart/openhinovoice.desktop` | `--background` によるシステムトレイ自動常駐 |
