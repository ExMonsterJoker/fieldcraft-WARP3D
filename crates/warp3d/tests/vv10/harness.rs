//! Live WARP3D 18.5.0 execution harness, process-global concurrency lock, provenance logging,
//! clean-run assertions, radial-width-weighted J averaging, and `ffs.rs` shadow audit.

#![allow(dead_code)]

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use fieldcraft_model::Model;
use fieldcraft_warp3d::runner::{Warp3dRunTelemetry, run_warp3d_with_telemetry};
use fieldcraft_warp3d::{
    CrackFrontSpec, RingExclusion, RingIntegral, StationProfile, Warp3dBinarySource, Warp3dError, Warp3dSolution, build_station_profiles,
    resolve_warp3d_binary,
};

use crate::MAX_WORKSTATION_RSS_KIB;
use crate::common::bench_threads;

static WARP3D_LIVE_LOCK: Mutex<()> = Mutex::new(());

pub fn vv_threads(max_cap: Option<usize>) -> usize {
    let base = bench_threads();
    match max_cap {
        Some(cap) => base.min(cap.max(1)),
        None => base,
    }
}

fn source_label(src: Warp3dBinarySource) -> &'static str {
    match src {
        Warp3dBinarySource::PrefsOverride => "PrefsOverride",
        Warp3dBinarySource::EnvFieldcraftBin => "FIELDCRAFT_WARP3D_BIN",
        Warp3dBinarySource::EnvWarp3dHome => "WARP3D_HOME",
        Warp3dBinarySource::Path => "PATH",
        Warp3dBinarySource::NotFound => "NotFound",
    }
}

pub fn run_serialized_warp3d(
    tag: &str,
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    threads_cap: Option<usize>,
) -> Option<(Warp3dSolution, Warp3dRunTelemetry)> {
    let _guard = WARP3D_LIVE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let status = resolve_warp3d_binary(None);
    let require = std::env::var_os("FIELDCRAFT_REQUIRE_WARP3D").is_some();
    if !status.valid {
        if require {
            panic!("[{tag}] FIELDCRAFT_REQUIRE_WARP3D is set but WARP3D binary is unavailable: {:?}", status.error);
        }
        eprintln!("[{tag}] skipping live WARP3D test ({:?})", status.error);
        return None;
    }

    let threads = vv_threads(threads_cap);
    let deck_path: Option<PathBuf> = std::env::var_os("FIELDCRAFT_VV_ARTIFACTS_DIR").map(|dir| {
        let safe_tag: String = tag.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
        PathBuf::from(dir).join(format!("{safe_tag}.inp"))
    });

    let cancel = AtomicBool::new(false);
    let res = run_warp3d_with_telemetry(model, step, crack, threads, deck_path.as_deref(), &cancel, None);
    let (sol, telem) = match res {
        Ok(pair) => pair,
        Err(Warp3dError::BinaryNotFound(msg)) if !require => {
            eprintln!("[{tag}] skipping live WARP3D test ({msg})");
            return None;
        }
        Err(e) => panic!("[{tag}] WARP3D execution failed: {e}"),
    };

    let bin_path = status.path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| "<unknown>".into());
    let is_windows_interop = cfg!(target_os = "linux") && bin_path.to_ascii_lowercase().ends_with(".exe");
    let rss_desc = match telem.peak_rss_kib {
        Some(kib) if is_windows_interop => format!("{kib} KiB (WSL interop stub; Windows host solver RSS not in /proc)"),
        Some(kib) => format!("{kib} KiB ({:.1} MiB)", (kib as f64) / 1024.0),
        None => "None (not available on this platform or sub-10ms exit)".into(),
    };
    println!(
        "[{tag}] PROVENANCE: bin={bin_path} source={} host={}/{} threads={threads} elems={} nodes={} eqs={} elapsed={:.2}s peak_rss={rss_desc} stdout_lines={} cutbacks={} nonconv={} warnings={}",
        source_label(status.source),
        std::env::consts::OS,
        std::env::consts::ARCH,
        model.elements().len(),
        model.nodes().len(),
        sol.static_result.stats.equations,
        telem.elapsed_secs,
        telem.total_stdout_lines,
        telem.adaptive_cutbacks,
        telem.non_convergence_notices,
        sol.warnings.len(),
    );
    Some((sol, telem))
}

pub fn assert_clean_run(tag: &str, planned_steps: usize, sol: &Warp3dSolution, telem: &Warp3dRunTelemetry) {
    assert_eq!(
        telem.adaptive_cutbacks, 0,
        "[{tag}] expected 0 adaptive cutbacks, got {}; samples={:?}",
        telem.adaptive_cutbacks, telem.sample_notices
    );
    assert_eq!(
        telem.non_convergence_notices, 0,
        "[{tag}] expected 0 non-convergence notices, got {}; samples={:?}",
        telem.non_convergence_notices, telem.sample_notices
    );
    assert!(!sol.domains_truncated, "[{tag}] WARP3D domain output was truncated");
    let expected_steps: Vec<usize> = (1..=planned_steps).collect();
    assert_eq!(sol.step_numbers, expected_steps, "[{tag}] incomplete WARP3D step numbers");

    for w in &sol.warnings {
        let is_benign_wedge_face = w.contains("possible error for element # loaded face");
        assert!(is_benign_wedge_face || (!w.contains(">>>") && !w.contains(">>>>>")), "[{tag}] solver warning/error prefix in warnings: {w}");
    }

    if planned_steps > 1 {
        let hist = sol.static_result.nonlinear.as_ref().expect("nonlinear history missing");
        assert_eq!(hist.increments.len(), planned_steps, "[{tag}] increment count mismatch");
        for (idx, inc) in hist.increments.iter().enumerate() {
            let expected_lf = ((idx + 1) as f64) / (planned_steps as f64);
            assert!(
                (inc.load_factor - expected_lf).abs() <= 1e-9,
                "[{tag}] increment {} load_factor={} != expected={expected_lf}",
                idx + 1,
                inc.load_factor
            );
        }
    }

    let app = sol.static_result.applied_total;
    let rx = sol.static_result.reaction_total;
    let app_norm = (app[0] * app[0] + app[1] * app[1] + app[2] * app[2]).sqrt();
    if app_norm > 1e-12 {
        let res = [app[0] + rx[0], app[1] + rx[1], app[2] + rx[2]];
        let res_norm = (res[0] * res[0] + res[1] * res[1] + res[2] * res[2]).sqrt();
        let rel_eq = res_norm / app_norm;
        assert!(rel_eq <= 1e-4, "[{tag}] global equilibrium error {rel_eq:.6e} > 1e-4 (applied={app:?}, reaction={rx:?})");
    }

    if cfg!(target_os = "linux")
        && let Some(rss) = telem.peak_rss_kib
    {
        assert!(rss <= MAX_WORKSTATION_RSS_KIB, "[{tag}] peak_rss_kib={rss} exceeds 5 GiB limit ({MAX_WORKSTATION_RSS_KIB})");
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WeightedJReport {
    pub j_weighted: f64,
    pub k_j_weighted: f64,
    pub ring_spread_kept: f64,
    pub kept_rings: usize,
}

pub fn radial_width_weighted_j(
    tag: &str,
    rings: &[RingIntegral],
    ring_outer_radii: &[f64],
    exclude_inner_count: usize,
    a: f64,
    e_prime: f64,
) -> WeightedJReport {
    assert!(!rings.is_empty(), "[{tag}] no rings present");
    println!("[{tag}] Per-ring diagnostics (a={a:.6} m):");
    let mut sum_j_dr = 0.0_f64;
    let mut sum_dr = 0.0_f64;
    let mut j_min = f64::INFINITY;
    let mut j_max = f64::NEG_INFINITY;
    let mut kept = 0usize;

    for r in rings {
        assert!(r.ring >= 1 && r.ring <= ring_outer_radii.len(), "[{tag}] unexpected ring index {}", r.ring);
        let r_in = if r.ring == 1 { 0.0 } else { ring_outer_radii[r.ring - 2] };
        let r_out = ring_outer_radii[r.ring - 1];
        let dr = r_out - r_in;
        assert!(dr > 0.0, "[{tag}] non-positive ring width at ring {}", r.ring);
        let kj = (e_prime * r.j.max(0.0)).sqrt();
        let marker = if r.ring > exclude_inner_count { "*" } else { " " };
        println!(
            "  {marker} ring {:2}: r_in/a={:.5}, r_out/a={:.5}, J={:.4} J/m^2, K_J={:.4} MPa*sqrt(m)",
            r.ring,
            r_in / a,
            r_out / a,
            r.j,
            kj / 1e6
        );
        if r.ring > exclude_inner_count {
            sum_j_dr += r.j * dr;
            sum_dr += dr;
            j_min = j_min.min(r.j);
            j_max = j_max.max(r.j);
            kept += 1;
        }
    }
    assert!(kept >= 2 && sum_dr > 0.0, "[{tag}] insufficient kept rings ({kept})");
    let j_weighted = sum_j_dr / sum_dr;
    let j_mean_unweighted = rings.iter().filter(|r| r.ring > exclude_inner_count).map(|r| r.j).sum::<f64>() / (kept as f64);
    let ring_spread_kept = (j_max - j_min).abs() / j_mean_unweighted.abs().max(1e-12);
    let k_j_weighted = (e_prime * j_weighted.max(0.0)).sqrt();
    println!(
        "[{tag}] Weighted J_bar={j_weighted:.4} J/m^2 (K_J={:.4} MPa*sqrt(m), kept={kept}, unweighted_spread={:.3}%)",
        k_j_weighted / 1e6,
        ring_spread_kept * 100.0
    );

    WeightedJReport { j_weighted, k_j_weighted, ring_spread_kept, kept_rings: kept }
}

pub fn run_ffs_shadow_audit(
    tag: &str,
    model: &Model,
    sol: &Warp3dSolution,
    exclude_count: usize,
    target_step: Option<usize>,
    j_weighted_ref: f64,
) -> (StationProfile, StationProfile, f64) {
    let step_no = target_step.or_else(|| sol.step_numbers.last().copied());
    let filtered: Vec<_> = match step_no {
        Some(s) => sol.fracture.iter().filter(|d| d.step == s).cloned().collect(),
        None => sol.fracture.clone(),
    };
    let (profs_count, _, _, _) = build_station_profiles(model, &filtered, RingExclusion::Count { count: exclude_count }, None);
    let (profs_auto, _, _, _) = build_station_profiles(model, &filtered, RingExclusion::Auto, None);
    let deep_count = profs_count.last().expect("missing deepest station (Count)").clone();
    let deep_auto = profs_auto.last().expect("missing deepest station (Auto)").clone();
    let shadow_delta = (deep_auto.j_mean - j_weighted_ref).abs() / j_weighted_ref.abs().max(1e-12);
    println!(
        "[{tag}] ffs.rs shadow audit: Count({exclude_count}) excluded={:?} J_mean={:.4}, Auto excluded={:?} J_mean={:.4}, delta_vs_weighted={:.4}%",
        deep_count.excluded_rings,
        deep_count.j_mean,
        deep_auto.excluded_rings,
        deep_auto.j_mean,
        shadow_delta * 100.0
    );
    (deep_count, deep_auto, shadow_delta)
}
