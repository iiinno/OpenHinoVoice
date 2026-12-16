<#
.SYNOPSIS
    OpenHinoVoice v1.0 1-command Windows real-machine primitive E2E smoke runner.
.DESCRIPTION
    Builds and executes `ohv-smoke` against the real Windows desktop (Win32 EDIT window,
    real clipboard sentinel, zero-focus-stealing overlay, SendInput Japanese injection,
    and 48kHz/16kHz PCM -> RingBuffer -> Downsampler -> HybridVadGate -> FormattingPipeline).
#>
[CmdletBinding()]
param(
    [switch]$DebugBuild
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$ManifestPath = Join-Path $RepoRoot "crates\ohv-e2e-harness\Cargo.toml"

if (-not (Test-Path $ManifestPath)) {
    Write-Error "Harness manifest not found: $ManifestPath"
    exit 1
}

$CargoArgs = @("run", "--manifest-path", $ManifestPath)
if (-not $DebugBuild) {
    $CargoArgs += "--release"
}

Write-Host "[ohv-smoke] Running real-behavior E2E probes on Windows..." -ForegroundColor Cyan
& cargo @CargoArgs
$ExitCode = $LASTEXITCODE

if ($ExitCode -ne 0) {
    Write-Host "[ohv-smoke] FAILED (exit code $ExitCode)" -ForegroundColor Red
    exit $ExitCode
}

Write-Host "[ohv-smoke] ALL PROBES PASSED" -ForegroundColor Green
exit 0
