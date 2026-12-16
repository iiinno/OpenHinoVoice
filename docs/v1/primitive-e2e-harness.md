# OpenHinoVoice v1.0 原始的・実挙動E2Eスモークハーネス (`ohv-smoke`)

> 設計思想: **「無駄に長い意味のないテストではなく、根本的かつ原始的なもの」**
> モックだらけの肥大化した単体テストを避け、毎回マイクに向かって喋らずとも「アプリが実機OS上で本当に動く」ことを数ミリ秒で証明するための最小・実挙動ハーネスです。

## 保証する4つの根本的不変条件 (Invariants)

1. **発話冒頭が絶対に欠けないこと (Issue #21 再発防止 / Preroll & VAD Closure)**
   - 48kHz の決定論的合成PCM（環境ノイズ → しきい値未満の静かな子音オンセット → 有声音発話 → 無音クローズ）を、実運用と同じ 10ms フレーム単位で `PcmRingBuffer` → `StreamingDownsampler16k` → `HybridVadGate` に流し込みます。
   - 250ms プリロール領域に静かなオンセット波形が欠損せず保持されていること、無音 420ms 経過後に発話が1回だけ綺麗に閉じること、さらに 16kHz の短いキーボード打鍵インパルスでは誤検知しないことを検証します。

2. **オーバーレイがフォーカスを絶対に奪わないこと (Zero Focus Stealing)**
   - Windows 実機上で本物の Win32 `EDIT` ウィンドウ (`CreateWindowExW`) を生成してフォーカスを与えた状態で、ダミーのオーバーレイウィンドウに `ohv_ui_overlay::win_layer::apply_windows_overlay_style(..., OverlayWindowStyle::default())` (`WS_EX_NOACTIVATE | WS_EX_TOPMOST`) を適用して表示します。
   - 表示後も `GetForegroundWindow()` が元の `EDIT` ターゲットのまま変化しないことをOSレベルで検証します。

3. **日本語テキストがOSのテキストボックスへ確実に着弾し、クリップボードを破壊しないこと (Real Injection & Clipboard Integrity)**
   - 実 Windows クリップボードへセンチネル文字列 (`OHV_CLIPBOARD_SENTINEL_2026`) を書き込んだ後、`FastInjector::default().inject("OpenHinoVoice実機テスト成功")` を実行します。
   - Win32 メッセージループを回した後に `GetWindowTextW` で `EDIT` コントロールの中身を直接読み出し、日本語文字列が一字一句そのまま着弾したこと、かつクリップボードのセンチネルが一切破壊されていないことを確認します。

4. **非ASRパイプラインの総オーバーヘッドが `< 5.0 ms` であり、日本語整形が決定論的に一致すること (Latency Budget & Tier-0 Accuracy)**
   - 48kHz→16kHz ダウンサンプル・リングバッファ・VAD・`FormattingPipeline`（Aho-Corasick 辞書置換・フィラー除去・`Chat` / `Code` プロファイル整形）の合計処理時間が `5.0 ms` 未満であることを実測し、出力文字列の完全一致を検証します。

## 構成ファイル

| ファイル | 役割 |
|---|---|
| `crates/ohv-e2e-harness/Cargo.toml` | `ohv-smoke` バイナリ定義（Windows 時のみ `ohv-ui-overlay` / `windows` をリンク） |
| `crates/ohv-e2e-harness/src/audio_probe.rs` | Linux/Colab・Windows 共通の PCM → RingBuffer → Downsampler → VAD → Formatter 実挙動プローブ |
| `crates/ohv-e2e-harness/src/win_target_probe.rs` | Windows 実機 Win32 `EDIT` / フォーカス / `SendInput` / クリップボード検証（非 Windows では `SKIP`） |
| `crates/ohv-e2e-harness/src/main.rs` | 全プローブを実行し、計測時間 (`ms`) 付きテーブルと終了コードを返す CLI ランナー |
| `scripts/e2e_smoke.ps1` | Windows 実機向け 1コマンド実行スクリプト |

## 実行方法

### Windows 実機（全4不変条件を検証）
```powershell
.\scripts\e2e_smoke.ps1
```
デバッグビルドで即座に回す場合:
```powershell
.\scripts\e2e_smoke.ps1 -DebugBuild
```

### Linux / Colab（音声・VAD・日本語整形パイプラインを検証、`win32` プローブは自動 `SKIP`）
```bash
cargo run --manifest-path crates/ohv-e2e-harness/Cargo.toml --release
```
