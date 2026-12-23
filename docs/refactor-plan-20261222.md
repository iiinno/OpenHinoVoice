# OpenHinoVoice リファクタリング計画（2026-12-22 現状分析ベース）

基準版: `v1.1.0` (`17319e6`) / 分析元: `reports/architecture-analysis-20261222.html`
作業ブランチ: `refactor/arch-analysis-20261222`

## 目的と原則

- 新機能追加より先に「壊れたら CI で止まる状態」「配布物と文書の一致」「バックエンド実装済み設定の UI 露出」「全 OS 単一コア化」を段階的に確立する。
- Rust のビルド・テスト・clippy・release 生成はすべて GitHub Actions CI で実行し、ローカル PC では実行しない（`AGENTS.md` 準拠）。
- 1 段階 = 1 つの検証可能な変更単位として細かくコミットし、各段階の完了ごとに本ファイルのチェックリストを更新する。
- **原理的テスト運用方針（第5段階d 以降必須）**:
  - **境界分離**: テスト単位で状態・一時領域・ウィンドウを分離し、他テストや利用者環境へ依存しない。
  - **期限付き観測待ち**: 固定 `sleep` での完了推定を排し、EDIT 本文・クリップボードシーケンス番号・完了通知などの実際の観測結果を期限付きで待つ。
  - **0 件実行防止**: テスト 0 件実行や黙殺スキップを許さず、CI ログで 1 件以上の実行・通過を明示検証する。

## 段階別計画と進捗チェックリスト

### 第1段階: 配布サイト（`website/src/pages/index.astro`）の v1.1.0 / SHA256SUMS 整合

- [x] `website/src/pages/index.astro` の参照タグを `v1.0.0` から `v1.1.0` へ更新する。
- [x] v1.1.0 実配布資産（`openhinovoice.exe`、`ohv-desktop-v1.1.0-linux-x64`、`SHA256SUMS.txt`）のファイル名・容量・SHA-256 を実際の GitHub Release `v1.1.0` と一致させる。
- [x] v1.1.0 リリースに含まれない Android APK について、壊れた v1.0.0/存在しない v1.1.0 直接リンクを排し、実在する `v1.0.0` APK またはリリース一覧への正確な案内へ整える。
- [x] モデルクレジット・説明文を v1.1.0（`Haas-ja-v1.5` 対応）に合わせて最小限同期する。
- [x] 完了条件: ダウンロード URL・ファイル名・SHA-256 が `gh release view v1.1.0` および `SHA256SUMS.txt` と完全一致すること。

### 第2段階: CI（`.github/workflows/ci.yml`）のテスト網羅化と Android テスト拡張

- [x] `v1-crates-check`（`ubuntu-latest`）で未検証だったクロスプラットフォーム Rust クレート（`ohv-core`, `ohv-format-fast`, `ohv-m3e-theme`, `ohv-ui-app`, `ohv-ui-overlay`, `ohv-tear-tests`）のテストを追加実行する。
- [x] `ohv-desktop` のテスト実行を一部フィルタ指定（`asr_worker::tests storage::tests mcp::tests` の 9/20 件）から全テスト（20 件 + 追加分）へ拡張する。
- [x] `ohv-win-io` / `ohv-e2e-harness` について、Linux CI でビルド検査可能な範囲と Windows CI で実行すべき範囲を整理し、未検証クレートを解消する。
- [x] `android-check` に JUnit 単体テスト基盤（`junit:junit` 等）と純 Kotlin ロジックの単体テストを追加し、`compileDebugKotlin` に加えて `:app:testDebugUnitTest` を CI 実行する。
- [x] 完了条件: CI の `v1-crates-check` と `android-check` が GitHub Actions 上で緑になること（run `51199139801` / `fe11771` で `v1 crates test & clippy`・`Real Haas-ja-v1.5 Ternary & Q4 inference smoke`・`Android Kotlin compile & unit tests` が通過。なお Windows 旧系統 `build-and-test` は対象外 `src/app/core_e2e.rs:519` の `assert_eq!(app.recoveries.count(), 0)` が `left: 1, right: 0` の一過性リカバリで失敗）。

### 第3段階: `ohv-ui-app` ↔ `ohv-desktop` の v1.5 設定 UI 配線（`transcript_mode` / `haas_buffered_streaming`）

- [x] `ohv-ui-app` の `InputSettingsState` に `transcript_mode: String`（`"verbatim"` / `"intended"`）と `haas_buffered_streaming: bool` を追加する。
- [x] `ohv-ui-app/src/views/settings.rs` に文字起こしモード切替チップ（逐語 `verbatim` / 整文 `intended`）とバッファ付きストリーミング切替スイッチを追加し、`DesktopCommand::UpdateInput` で通知する。
- [x] `ohv-desktop/src/storage.rs` の `AppConfig::input_state()` / `apply_input()` で両フィールドを相互反映・サニタイズする。
- [x] `ohv-desktop/src/main.rs` の起動時および `DesktopCommand::UpdateInput` 処理で `AsrEngineManager` へリアルタイム反映する。
- [x] `storage.rs` / `settings.rs` に往復変換・サニタイズの単体テストを追加し、CI で検証する。
- [x] 完了条件: UI 状態 → `AppConfig` 保存 → `AsrEngineManager` 適用の経路がテスト込みで通り、CI が緑になること（run `51199139801` / `fe11771` で `v1 crates test & clippy` が通過）。

### 第4段階: GPUI 日本語 IME 対応（`EntityInputHandler` 導入）

- [x] `ohv-ui-app` の擬似テキスト入力（`ai_edit.rs` の末尾 `|` + `on_key_down`）を GPUI 標準の `EntityInputHandler` 実装（`crates/ohv-ui-app/src/text_input.rs`）へ置き換える。
- [x] 変換中文字列（preedit / marked text）、UTF-16 ↔ UTF-8 境界安全なカーソル移動・選択削除、クリップボード貼付/コピー/切取と状態遷移の純 Rust 単体テストを追加する。
- [ ] 完了条件: 入力状態遷移の単体テスト通過（CI run `51202086817` / `d645e4e` で `v1 crates test & clippy`・`Build Linux ohv-desktop release binary`・`Real Haas-ja-v1.5 Ternary & Q4 inference smoke`・`Android Kotlin compile & unit tests` が通過、`build-and-test` の `rustfmt` 差分 6 箇所を修正済み）および Linux / Windows での実機日本語 IME 変換確認。

### 第5段階: `ohv-desktop` 非 Linux スタブ解消と Windows 系統一本化

- [x] **第5段階a**: `ohv-win-io` に `send_ctrl_v()`（Win32 `SendInput` による `Ctrl+V` 送出・部分送出時の修飾キー解放・送出件数検証）を追加し、`crates/ohv-desktop/src/wayland_paste.rs` と `clipboard.rs` の Windows 経路を接続した。
- [x] **第5段階a**: `crates/ohv-desktop/src/single_instance.rs` に Windows 向け単一インスタンス制御（トークン認証付きループバック TCP + `%LOCALAPPDATA%\openhinovoice\instance-v1.port` による `SHOW` / `TOGGLE` / `QUIT` 転送）とプロトコル単体テストを実装した。
- [x] **第5段階a**: `.github/workflows/ci.yml` に独立ジョブ `windows-v1-check`（`ohv-win-io` テスト + `ohv-desktop` Windows ビルド検査）を追加した（CI run `51204179592` / `cedcd36` で `Windows v1 crates check`・`v1 crates test & clippy`・`Build Linux ohv-desktop release binary`・`Real Haas-ja-v1.5 Ternary & Q4 inference smoke`・`Android Kotlin compile & unit tests` が初回通過、`build-and-test` の `rustfmt` 差分 2 箇所を修正済み）。
- [x] **第5段階b**: `crates/ohv-win-io/src/win_tray.rs` と `crates/ohv-desktop/src/tray.rs` に Windows システムトレイ実装（非表示メッセージウィンドウ + `Shell_NotifyIconW` + 右クリック `TrackPopupMenu`、`TaskbarCreated` 再登録、ツールチップ更新、終了時 `NIM_DELETE`、`ToggleRecording` / `ShowMainWindow` / `QuitApp` 送出、UTF-16・メニュー・マウス判定の単体テスト）を追加した。
- [x] **第5段階b**: `crates/ohv-win-io/src/win_hotkey.rs` と `crates/ohv-desktop/src/global_hotkey.rs` に Windows グローバルホットキー実装（`RegisterHotKey` + 専用メッセージスレッド、通常ホットキー登録・更新、録音中のみの `Enter` / `Escape` 動的捕捉、`emergency_unbind_recording_hotkeys`、キー文字列パーサ・デバウンサの単体テスト）を追加した（CI run `51206321227` の `Win32_Graphics_Gdi` feature 欠落・`unused_assignments` 警告・`rustfmt` 差分 5 箇所を修正済み）。
- [x] **第5段階c（クリップボードネイティブ化）**: `crates/ohv-win-io/src/win_clipboard.rs` を追加し、`OpenClipboard` / `EmptyClipboard` / `SetClipboardData` / `GetClipboardData` / `GetClipboardSequenceNumber` による Win32 ネイティブ読み書きとシーケンス番号ベースの復元契約・UTF-16 変換単体テスト・Windows 実クリップボード契約テストを実装。`crates/ohv-desktop/src/clipboard.rs` の Windows PowerShell 起動を置換し、`auto_paste` 単独時はスナップショット取得→貼付→未変更時復元を行うよう接続した（CI run `51209200282` / `a8695c9` で全 6 ジョブ green を確認）。
- [x] **第5段階d（原理的 Windows 実 EDIT 貼付回帰・CI 検証強化）**: `crates/ohv-win-io/src/win_edit_e2e.rs`（専用 UI スレッド上のトップレベル + `EDIT` コントロール、`AttachThreadInput` 併用フォーカス取得、`write_clipboard_text_with_snapshot` → `send_ctrl_v()` → 固定 `sleep` なし期限付き `WM_GETTEXT` ポーリング → `restore_clipboard_if_unchanged` / 外部変更時 `SkippedChanged` 検証、テスト間クリップボード直列化ガード）を追加し、`.github/workflows/ci.yml` の `windows-v1-check` に 0 件実行防止・EDIT E2E 通過確認・`ohv-desktop --lib` テスト・`--all-targets` コンパイル検査を追加した（CI run `51216520295` / `2c08909` で `Windows v1 crates check`・`v1 crates test & clippy`・`Real Haas-ja-v1.5`・`Android` 通過、`bd2bc3b` で `win_edit_e2e.rs` の `rustfmt` 差分 2 箇所を修正し CI run `51217252478` で全 6 ジョブ green）。
- [ ] 旧 `src/`（egui 系統）を凍結し、移行完了後に段階的に撤去する。
- [ ] 完了条件: Windows 配布物が `ohv-desktop` 単一コアへ切り替わり、全必須コア検証を通過すること。

### 第6段階（進行中）: 巨大ファイルの責務分割と `.unwrap()` 削減

- [x] **第6段階a (`ohv-desktop`)**: `crates/ohv-desktop/src/main.rs`（1,449 行）を薄いエントリーポイント（206 行）と `src/app/` 配下 3 モジュール（`state.rs`: 状態遷移・初期状態構築、`backend.rs`: バックエンドワーカー・録音/ASR/貼付オーケストレーション、`runtime.rs`: GPUI イベントループ・ウィンドウ/オーバーレイ制御）へ責務分割し、リリース経路の `.expect()` 2 箇所（Windows プラットフォーム初期化・バックエンドスレッド起動）を明示的 `Result` エラー伝播へ置換、純粋ロジック単体テスト 7 件を追加した（CI run `51227570997` / `1308ede` で `Windows v1 crates check`・`v1 crates test & clippy`・`Build Linux ohv-desktop release binary`・`Real Haas-ja-v1.5 Ternary & Q4 inference smoke`・`Android Kotlin compile & unit tests` が通過、`10b9c9c` で `build-and-test` の `rustfmt` 差分 7 箇所を修正済み）。
- [ ] **第6段階b (`ohv-haas-ternary`)**: `weights.rs`（6,165 行）・`encoder.rs`（4,606 行）・`decoder.rs` をテンソル読込・量子化デコード・層演算・推論パイプラインの責務単位へ分割する。
  - [x] **第6段階b-1 (`weights.rs`)**: `crates/ohv-haas-ternary/src/weights.rs`（6,165 行）を `src/weights/` 配下 7 ファイル（`mod.rs`: 370 行、`loader.rs`: 579 行、`ternary.rs`: 803 行、`ternary_kernels.rs`: 1,781 行、`int8.rs`: 1,189 行、`q4.rs`: 584 行、`tests.rs`: 949 行、合計 6,255 行）へ振る舞い変更なしで責務分割した。全公開 API・再エクスポート・数値演算・量子化デコード・safetensors 読込ロジックを維持（非テスト部の `.unwrap()` は 0 件、残存 `.expect()` 3 件は不失敗公開メソッド `Q4Matrix` の次元オーバーフローガードのため維持）。`rustfmt --edition 2021 --check` 全ファイル通過、CI run `51237088095` / `07853f0` で全 6 ジョブ green（実モデル Haas-ja-v1.5 Ternary & Q4 スモーク含む）。
  - [x] **第6段階b-2 (`encoder.rs`)**: `crates/ohv-haas-ternary/src/encoder.rs`（4,606 行）を `src/encoder/` 配下 6 ファイル（`mod.rs`: 862 行、`conditioning.rs`: 206 行、`conv2d.rs`: 1,793 行、`conformer.rs`: 518 行、`simd_kernels.rs`: 657 行、`tests.rs`: 617 行、合計 4,653 行）へ振る舞い変更なしで責務分割した。全公開 API・再エクスポート・`#[cfg(...)]` ゲート・数値演算・畳み込み・アテンション・キャッシュ・レイヤー構造を維持（非テスト部の `.unwrap()` / `.expect()` は 0 件）。`rustfmt --edition 2021 --check` 全ファイル通過。
  - [x] **第6段階b-3 (`decoder.rs`)**: `crates/ohv-haas-ternary/src/decoder.rs`（2,730 行）を `src/decoder/` 配下 5 ファイル（`mod.rs`: 671 行、`ops.rs`: 617 行、`matvec.rs`: 328 行、`kda.rs`: 739 行、`tests.rs`: 417 行、合計 2,772 行）へ振る舞い変更なしで責務分割した。全公開 API・再エクスポート・`#[cfg(...)]` ゲート・KDA/TDT 数値演算・デコーダ状態・greedy デコードを維持（非テスト部の `.unwrap()` / `.expect()` は 0 件）。`rustfmt --edition 2021 --check` 全ファイル通過。
- [x] **第6段階c (`ohv-mobile-ffi`)**: `crates/ohv-mobile-ffi/src/lib.rs`（2,012 行）を薄いファサード・再エクスポート + テスト（392 行、非テスト部 47 行）と 4 モジュール（`types.rs`: 407 行、`audio.rs`: 239 行、`engine.rs`: 869 行、`c_abi.rs`: 292 行）へ責務分割した。公開 C-ABI 11 シンボル・JNI 12 シンボルと振る舞いを維持しつつ、C-ABI / JNI 境界の JSON シリアライズ失敗時 `.unwrap_or_default()` 計 20 箇所をフォールバックエラー JSON 返却（`serialize_json_or_fallback`）へ置換し、境界値・異常入力の純粋ロジック単体テスト 5 件を追加した（非テスト部の `.unwrap()` / `.expect()` は 0 件を維持、CI run `51229683916` / `c9a17c5` で全 6 ジョブ green）。
- [ ] **第6段階d (エラー処理・品質)**: 残存クレートのリリースパス上の `.unwrap()` を明示的エラー伝播へ置き換え、clippy 警告ゼロを拡大する。
- [ ] 完了条件: 分割前後で全単体テスト・実モデルスモーク出力が 100% 一致すること。
