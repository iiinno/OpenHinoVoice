//! `ohv-smoke` — Primitive, fundamental, real-behavior E2E smoke runner for OpenHinoVoice v1.0.

mod audio_probe;
mod win_target_probe;

use std::process::ExitCode;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProbeStatus {
    Pass,
    Fail,
    Skip,
}

impl ProbeStatus {
    fn tag(self) -> &'static str {
        match self {
            ProbeStatus::Pass => "PASS",
            ProbeStatus::Fail => "FAIL",
            ProbeStatus::Skip => "SKIP",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProbeResult {
    pub name: &'static str,
    pub status: ProbeStatus,
    pub elapsed_ms: f64,
    pub detail: String,
}

fn main() -> ExitCode {
    let t_all = Instant::now();

    let mut results = Vec::new();
    results.extend(audio_probe::run_audio_probes());
    results.extend(win_target_probe::run_win_target_probes());

    println!("OpenHinoVoice v1.0 原始E2Eスモーク検証 (ohv-smoke)");
    println!("{:<38} | {:<4} | {:>8} | 詳細", "Probe", "状態", "計測(ms)");
    println!("{:-<38}-+-{:-<4}-+-{:-<8}-+-{:-<44}", "", "", "", "");

    let mut failed = 0usize;
    let mut skipped = 0usize;
    for r in &results {
        match r.status {
            ProbeStatus::Fail => failed += 1,
            ProbeStatus::Skip => skipped += 1,
            ProbeStatus::Pass => {}
        }
        println!(
            "{:<38} | {:<4} | {:>8.3} | {}",
            r.name,
            r.status.tag(),
            r.elapsed_ms,
            r.detail
        );
    }

    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;
    let passed = results.len() - failed - skipped;
    println!(
        "\n結果: PASS={} / SKIP={} / FAIL={} (合計 {:.2} ms)",
        passed, skipped, failed, total_ms
    );

    if failed > 0 {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
