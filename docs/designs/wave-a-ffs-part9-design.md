# Wave A — Unified `crates/ffs_part9` API 579-1 (2021) Part 9 Engine

* **Author:** Aris Akbar Prabowo (`ex.monster.joker@gmail.com`)
* **Status:** Proposed
* **Date:** 2026-12-15
* **Parent Plan:** [api579_part9_completion_and_vv10_plan.md](./api579_part9_completion_and_vv10_plan.md) (§3 superseded for Wave A)
* **Baseline Commit:** `origin/warp3d/develop` at `08f4721c` (rebasing local `warp3d/develop` from `83b3c18a` before branching PR A1)

--------------------------------------------------------------------------------

## Overview

Wave A expands `crates/ffs_part9` into a standalone (`Class::Standalone`), `libm`-only, `wasm32-unknown-unknown`-compatible API 579-1 / ASME FFS-1 (December 2021) Part 9 fracture assessment engine and wires it into `crates/engine` and `crates/ui-egui` across two sequential PRs:

* **PR A1 (Core Library + `units::FFS` Sync + V&V 10 Gate):** Standardizes internal Rust temperatures on Kelvin (`_k`) and stresses/SIFs/energies on SI (`Pa`, `Pa·√m`, `J`, `m`) behind unit-neutral JSON wire keys; adds Annex 9F fracture toughness models (`AsmeExemption`, `CvnOptionB`, `CvnOptionC`, `MasterCurve`) and `UpperShelfCap`; implements Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$, a shared coarse-scan + bisection first-crossing solver for all `secondary_override` paths, opt-in coplanar mixed-mode $K_{\text{eff}}$, `Api579Annex9H`, `StationSelection::Annex9I`, Level 3 Method A partial safety factors (`method_a_psf`), `DiagnosticSeverity::Info` with `(severity, code)` deduplication, and `units::FFS` pointer sync for any emitted provenance fields. Targets `< 0.5%` agreement against published ASME V&V 10 code benchmarks and Euro Fracture Toughness Dataset scatter/scaling validation in [verification.md](../verification.md).
* **PR A2 (Annex 9J MAT/MPT + Engine/UI Wiring):** Adds Annex 9J Minimum Allowable Temperature (MAT) and Maximum Permissible Pressure (MPT) sweeps (`crates/ffs_part9/src/mat.rs`); exposes `results.ffs.mat` in `crates/engine` with `Dim::Joule` and additive nested `forms.rs` schema blocks while keeping all 24 existing flat `FAD_CONFIG` fields unchanged; eliminates duplicate profile aggregation on CSV export; appends modifier provenance columns to `ffs_csv_table()`; adds progressive Wave A FAD controls and a MAT/MPT tab in `crates/ui-egui/src/ffs_panel.rs`; and updates [units.md](../units.md), [features.md](../features.md), and §3 of [api579_part9_completion_and_vv10_plan.md](./api579_part9_completion_and_vv10_plan.md).

## The Problem

Today, `crates/ffs_part9` supports only direct `KMat` / `JIc` toughness inputs, Mode-I primary driving forces, and single-increment or radial-load-path FAD evaluation. Engineers assessing ferritic pressure equipment in the ductile-brittle transition or upper-shelf regimes face four gaps:

1. **Missing API 579-1 (2021) Part 9 assessment models:** Users cannot derive toughness from ASME UCS-66 exemption curves, Charpy V-Notch correlations, or ASTM E1921 Master Curve parameters ($T_0$) with upper-shelf caps; cannot apply Annex 9H $T$-stress constraint shifts, Annex 9I front-averaged $K_I$, Level 3 Method A partial safety factors, coplanar mixed-mode $K_{\text{eff}}$, or Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$ interaction; and cannot generate Annex 9J MAT/MPT operating envelopes.
2. **Unit-conversion hazards on new physical quantities:** FieldCraft solves and stores SI (`K`, `Pa`, `J`, `m`), while default display presets use `°C`/`MPa`/`mm` (`Preset::MmTonneS`) or `°F`/`psi`/`in` (`Preset::InLbfS`). Without explicit schema rules, sub-zero Celsius/Fahrenheit inputs fail positive-only UI guards, temperature shifts (`delta_t0`) offset by `-273.15 °C`, Charpy energies mis-scale by `1000×` under `mJ` defaults, and Rust `_k`/`_pa` field names leak onto display-unit JSON keys.
3. **Profile recomputation and non-monotonic sweep hazards:** Naive MAT/MPT sweeps (`<= 100` temperatures × `<= 32` bisection steps) would allocate `BTreeMap`s and trajectory vectors thousands of times on the `wasm32` UI thread, and plain bisection can miss interior $\Phi$ peaks whenever secondary stresses are active.
4. **Incompatibility risks in schema and diagnostics:** Rewriting the 24 existing flat `FAD_CONFIG` fields in `crates/engine/src/cmd/forms.rs` would break `units::convert_params` and `schema::field_at` on legacy scripts, while adding `DiagnosticSeverity::Info` without updating downstream consumers would break exhaustive UI matches and inflate warning counts in `crates/warp3d/src/check.rs` pre-flight checks.

Wave A must close these Part 9 gaps while preserving bit-identical results for existing `KMat` / `JIc`, flat `fad/*`, and Mode-I workflows.

## Goals

* **Complete API 579-1 (2021) Part 9 core in PR A1:**
  * Enforce Kelvin (`_k`) and SI internal fields inside `crates/ffs_part9` behind unit-neutral wire keys, with post-conversion `> 0.0 K` / `< 73.15 K` guards and centralized °C↔K helpers.
  * Implement Annex 9F toughness models (`AsmeExemption`, `CvnOptionB`, `CvnOptionC`, `MasterCurve`) and `UpperShelfCap` (applied only to Annex 9F transition models so `KMat`/`JIc` remain bit-identical), Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$ with a shared first-crossing solver for all `secondary_override` paths, opt-in mixed-mode $K_{\text{eff}}$, `Api579Annex9H`, `StationSelection::Annex9I` (allowed alongside `Api579Annex9H`), and Level 3 Method A PSFs.
  * Add `DiagnosticSeverity::Info` (`Error < Warning < Info`) with `(severity, code)` deduplication and priority sorting, update `ffs_panel.rs` and `crates/warp3d/src/check.rs`, keep `units::FFS` synchronized with any new `FfsReport` provenance fields, and pass the PR A1 ASME V&V 10 gate documented in [verification.md](../verification.md).
* **Deliver Annex 9J MAT/MPT and Engine/UI wiring in PR A2:**
  * Structure `crates/ffs_part9` internally around `PreparedStationSet` and a slice-based `evaluate_front_state()` helper (avoiding per-iteration `Vec`/`BTreeMap` allocations) to drive both `evaluate()` and `crates/ffs_part9/src/mat.rs` without duplicate profile aggregation on CSV export.
  * Implement Annex 9J Minimum Allowable Temperature (MAT) and Maximum Permissible Pressure (MPT) sweeps under `FadOption::Option1` with primary-only $\lambda$-scaling and dynamic 9H.
  * Register `results.ffs.mat` in `units::REPLIES`, add `Dim::Joule` and additive nested `forms.rs` blocks while keeping all 24 flat `FAD_CONFIG` fields intact, append provenance columns after `t_33_mean` in `ffs_csv_table()`, add progressive UI controls and a MAT/MPT tab in `ffs_panel.rs` routed uniformly through `app.run("results.ffs.mat", ...)`, and sync [units.md](../units.md), [features.md](../features.md), and §3 of [api579_part9_completion_and_vv10_plan.md](./api579_part9_completion_and_vv10_plan.md).
* **Maintain architecture and safety invariants:** Keep `crates/ffs_part9` as `Class::Standalone` (`libm`-only, `wasm32-unknown-unknown`-compatible, zero workspace deps; see [architecture.md](../architecture.md)) with zero `unwrap()`/`panic!`/`unsafe` in non-test crates.

## Non-Goals

| Deferred Item | Target Wave / Owner | Reason Deferred |
| :--- | :--- | :--- |
| Multi-point CVN `tanh` regression fitter (Eq. 9F.14–9F.16 / 9F.19) & Level 3 Method D (`JRCurve` + `tearing_steps`) | PR A1b / Wave C | Lack Wave A FEA/material-table producers |
| Thermal/heat BCs (`native_fracture.rs`), transient shock-chilling bridge, `solve_static_split_rhs()`, `secondary_pairing`, Annex 9D WRS | Wave B | Requires solver dual-RHS and thermal coupling |
| Automated EPP arc-length limit-load collapse, Annex 9G.4 $J$-inferred $\sigma_{\text{ref}}$, Annex 9E 1D COA / LBB | Wave C | Requires nonlinear Riks/COA solver pipelines |
| Sec. 9.3.6 multi-flaw interaction & Sec. 9.5.1 subcritical fatigue/SCC remaining life | Wave D | Requires multi-flaw pre-processor and cyclic stepping |
| Closed-form Annex 9B/9C and Para. 9J.2.1 flaw compendia, runtime `psf_a`, `RolfeNovak`, BS 7910 / R6 Method E | Out of scope | 3D FEA provides crack geometry/SIFs; API 579-1 (2021) scope only |

## Open Questions

* **PR A1 Verification Gate (PTB-14 curved-front `Annex9I`):** Curved-front arc-length `s_length` vs. parametric $\phi$ integration in `StationSelection::Annex9I` will be checked against API 579-2 / PTB-14 (2023) during PR A1. If any curved-front benchmark diverges by `>= 0.5%`, the fallback (either shipping `s_length` with an explicit curved-front caveat or introducing optional parametric angle $\phi$ weights in PR A1) is owned by the PR A1 author before merge.

## Critical User Journeys (CUJs)

### CUJ 1: Brittle-to-Transition FAD Assessment with Annex 9F, 9H, and 9I

* **Given:** A solved linear or elastic-plastic 3D fracture step containing ring-filtered `k_i_mean`, `t_11_mean`, and `s_length` along the crack front, with display units set to `Preset::MmTonneS` (`°C`, `MPa`, `mm`).
* **When:** The user configures `results.ffs` (or the FFS UI panel) with an Annex 9F toughness model (`AsmeExemption`, `CvnOptionB`, `CvnOptionC`, or `MasterCurve`), enables `Api579Annex9H` constraint shifting, and selects `StationSelection::Annex9I` (or `Governing`).
* **Then:** `Dim::Joule` keeps bare Charpy energies (`28 J`, `100 J`) in Joules, `Dim::Temperature` accepts sub-zero `°C`/`°F` values into Kelvin conversion without pre-conversion `min > 0.0` rejections, `Annex9I` integrates tensile Mode-I $K_I$ over ordered `s_length`, `Api579Annex9H` selects the conservative front-wide `max(t_11_eff)` shift (returning `FfsError::param` if any station lacks `t_11_mean`), and `results.ffs` returns display-unit verdicts via `units::convert_reply` without breaking legacy flat `fad/*` script fields.

### CUJ 2: Manual Primary + Secondary Assessment with Sec. 9.4.3 $\Phi$ and Method A PSFs

* **Given:** A solved primary-load step (on a crack mesh whose geometry already includes any Annex 9G Para. 9G.4 Step 15 flaw-size factor) where the user supplies a secondary/residual driving-force estimate (`k_i_sr`, `sigma_ref_sr`, `t_11_sr`) and requires Level 2 $\Phi(L_r, L_r^{SR})$ interaction or Level 3 Method A partial safety factors (`psf_p`, `psf_sr`, `psf_k`).
* **When:** The user submits `secondary_override` (`Additive | Partitioned`, `Constant | ProportionalToLoadFactor`) and optional `method_a_psf` through `results.ffs`.
* **Then:** Validation enforces parameter bounds and rejects incompatible `Option3` / $K_J$ pairings, `evaluate_front_state()` clamps negative $K_I^{SR}$ to `0.0` per API 579-1 Para. 9.4.3.2 Step 9 (under `Additive`) and computes $\Phi(L_r, L_r^{SR})$, the shared first-crossing solver computes `reserve_factor` for all `secondary_override` paths while radial `reserve_factor(...)` remains unchanged for primary-only assessments, and CSV export appends provenance columns after `t_33_mean`.

### CUJ 3: Annex 9J MAT / MPT Envelope Generation and UI Inspection

* **Given:** A solved linear `Static` (or Step-1 elastic-scaled) fracture step, an Annex 9F temperature-dependent toughness specification, and `LrInput::ReferenceStress` or `LrInput::DirectLoadRatio`.
* **When:** The user opens the MAT/MPT tab in `ffs_panel.rs`, runs `results.ffs.mat` across a bounded temperature grid (`<= 100` points), toggles display units (`°C` ↔ `°F`, `MPa` ↔ `psi`), and clicks `"Export CSV…"`.
* **Then:** `results.ffs.mat` runs the slice-based `evaluate_front_state()` sweep in SI (`<= 32` bisection steps per temperature, preceded by a bounded coarse bracket scan when `secondary_override` is active), `units::convert_reply` converts the `MatReport` reply into active display units via `units::FFS_MAT`, `ffs_panel.rs` caches the reply under `MatCacheKey` (including `units_label`, mirroring `FfsCacheKey`) and renders it directly without double conversion, each temperature point reports its `MatPointStatus`, and `"Export CSV…"` routes to `results.ffs.mat`.

## Technical Plan (Architecture)

Wave A preserves `crates/ffs_part9`'s `Class::Standalone` (`L0`), `libm`-only, and `wasm32-unknown-unknown` boundaries (below `apps/` in [architecture.md](../architecture.md)) while keeping existing `KMat` / `JIc`, flat `fad/*`, and radial `reserve_factor(...)` paths backward-compatible.

### 1. System Boundary & Data Flow

```mermaid
flowchart TD
    UI["L7: crates/ui-egui (ffs_panel.rs, lib.rs, reply.rs)"] -->|"app.run('results.ffs' / 'results.ffs.mat', display params)"| ENG["L6: Session::execute & units::convert_params/reply"]
    ENG -->|"SI FfsRequest / MatRequest"| CMD["L6: cmd/ffs.rs & cmd/ffs_mat.rs"]
    CMD -->|"SI model + fracture step"| ENG_FFS["L6: crates/engine/src/ffs.rs"]
    ENG_FFS -->|"aggregate_profiles() [pub(crate)]"| TIER1["L0 ffs_part9: PreparedStationSet + all_profiles"]
    TIER1 -->|"station slices"| TIER2["L0 ffs_part9: evaluate_front_state() [pub(crate)]"]
    TIER2 -->|"FAD verdict + Copy diag flags"| TIER3A["L0 ffs_part9: evaluate() + first-crossing solver"]
    TIER2 -->|"MAT/MPT sweep + Copy diag flags"| TIER3B["L0 ffs_part9: mat::evaluate_mat()"]
    TIER3A -->|"FfsReport (SI) + all_profiles"| CMD
    TIER3B -->|"MatReport (SI)"| CMD
    CMD -->|"units::convert_reply (FFS / FFS_MAT)"| UI
```

### 2. Units, Kelvin (`_k`) Contract, and Engine Schema Boundary

1. **Internal Kelvin (`_k`) & SI Suffixes vs. Unit-Neutral Wire Keys:**
   * Inside `crates/ffs_part9`, all Rust temperature fields use `_k` suffixes (`assessment_temp_k`, `t0_k`, `t_ref_k`, `t_28j_k`, `test_temp_k`, `delta_t0_k`, `delta_t0_min_k`, `t_min_k`, `t_max_k`, `temp_k`, `mat_k`) and all stress/SIF/energy/length fields store SI (`Pa`, `Pa·√m`, `J`, `m`).
   * JSON/form/reply wire fields strip unit suffixes via `#[serde(rename = ...)]` (`assessment_temp`, `t_0`, `t_ref`, `t_28j`, `test_temp`, `delta_t0`, `delta_t0_min`, `t_min`, `t_max`, `temp`, `mat`, `k_i_sr`, `sigma_ref_sr`, `t_11_sr`, `sigma_ys`, `specimen_width`, `thickness`, `use_energy`, `k_max`, `ref_pressure`, `p_allow`) so display-unit payloads never appear under keys named `*_k` or `*_pa`.
   * Empirical API 579-1 Annex 9F °C↔K conversions (`t_c = t_k - 273.15`, `t_k = t_c + 273.15`) live in one centralized helper module inside `crates/ffs_part9`, with `// unit-factors: API 579-1 Annex 9F empirical equation uses °C` placed strictly on lines containing `273.15` (satisfying `xtask/src/unit_factors.rs`, which rejects `// unit-factors:` on lines lacking a flagged `FACTORS` literal such as `10.0e6` or `220.0e6`).
   * Post-conversion validation enforces `t_k > 0.0` (hard `FfsError::param`) and emits `DiagnosticSeverity::Warning` (`ffs.temperature.below_73k`) when `t_k < 73.15 K` (`-200 °C`).

2. **`Dim::Joule`, Pre-Conversion UI Guards, & `units::FFS` Sync:**
   * In `crates/engine/src/schema.rs` (PR A2), add `Dim::Joule` returning `Some(Quantity::Energy)` in `Dim::quantity()` and `Some("J")` in `Dim::fixed()`, and update [units.md](../units.md) to document `Dim::Joule` as the second fixed-unit dimension alongside `Dim::Degree`. Bare Charpy inputs (`cvn = 28`, `use_energy = 100`) stay in Joules under `Preset::MmTonneS` / `MmGMs` (`mJ` defaults) and `Preset::InLbfS`, while explicit unit strings (`"28 mJ"`) still convert via `ToTarget::number`.
   * In `crates/engine/src/cmd/forms.rs` (PR A2), preserve all 24 existing flat `FAD_CONFIG` fields unchanged so `units::convert_params`, `schema::problems`, and `schema::field_at` stay valid for legacy `fad/*` scripts. Extend `toughness_mode` + flat Annex 9F fields uniformly with `k_mat`/`j_ic`, and append additive nested `Kind::Variants` / `Kind::Group` blocks (`upper_shelf_cap`, `constraint`, `method_a_psf`, `secondary_override`) plus `RESULTS_FFS_MAT`.
   * Temperature inputs in `forms.rs` use `num(..., D::Temperature)` without `min > 0.0` so pre-conversion validation in `crates/ui-egui/src/form.rs` accepts sub-zero `°C`/`°F` inputs while post-conversion validation enforces `> 0.0 K`. Temperature shifts (`delta_t0_min`) use `D::TemperatureDifference`.
   * In `crates/engine/src/units.rs`, `REPLIES` and `GEOMETRY_REPLIES` control command reply conversion (`Frame::Si` means stored values are SI and `convert_reply` converts registered pointers to display units). Update `units::FFS` in **PR A1** for every dimensional provenance field emitted on `FfsReport` (`"/fad/k_mat_uncapped"` as `Dim::StressIntensity`, `"/fad/delta_t0"` and `"/fad/*/delta_t0"` as `Dim::TemperatureDifference`), and in **PR A2** move `("results.ffs", FFS)` out of `GEOMETRY_REPLIES` into `REPLIES` alongside `("results.ffs.mat", FFS_MAT)`.

### 3. API 579-1 (2021) Part 9 Core Kernel (PR A1)

1. **Annex 9F Fracture Toughness (`crates/ffs_part9/src/toughness.rs`):**
   * Retain `ToughnessInput::KMat { value }` and `ToughnessInput::JIc { value, plane_strain }`. Add four `#[non_exhaustive]` variants (`#[serde(tag = "type", rename_all = "snake_case")]`):
     * `AsmeExemption`: UCS-66 Curve Groups A–D (API 579-1 Para. 9F.4.2.2 Eq. 9F.54–9F.59) with `low_sulfur: bool` (`#[serde(default)]` = `false`, selecting high-sulfur `> 0.01%` S Eq. 9F.57–9F.59 by default vs. low-sulfur `<= 0.01%` S Eq. 9F.56). Fields: `curve: Ucs66Curve` (`A | B | C | D`), `low_sulfur: bool` (`low_sulfur`), `assessment_temp_k: f64` (`assessment_temp`, `> 0.0`), `prob: Option<f64>` (`toughness_prob`, `(0.0, 1.0)`, default `0.05`), `b_eff_m: Option<f64>` (`b_eff`, `> 0.0`, default `0.025` m per SI Eq. 9F.48). $\sigma_{ysA}$ in Eq. (9F.54)/(9F.57) resolves from `FadConfig::sigma_ys` / crack-zone material initial yield (`> 0.0`).
     * `CvnOptionB`: Single-temperature CVN test per API 579-1 Para. 9F.4.3.2 Option B (Eq. 9F.60 $C_{V\text{-LS}}$, Eq. 9F.62 $C_{V\text{-US}}$, Eq. 9F.68 $C$, Eq. 9F.70 $T_{28\text{J}}$, Eq. 9F.74 $T_0$, Eq. 9F.84 $K_{Jc}$, plus subsize width correction Eq. 9F.13). Fields: `cvn_j: f64` (`cvn`, `> 0.0`), `test_temp_k: f64` (`test_temp`, `> 0.0`), `sigma_ys_pa: Option<f64>` (`cvn_sigma_ys`, `> 0.0`, falling back to `FadConfig::sigma_ys` / crack-zone material initial yield and held fixed at test/room temperature during MAT/MPT sweeps), `specimen_width_m: Option<f64>` (`specimen_width`, `(0.0, 0.010]`, default `0.010` m), `assessment_temp_k: f64` (`assessment_temp`, `> 0.0`), `prob: Option<f64>` (`toughness_prob`, `(0.0, 1.0)`, default `0.05`), `b_eff_m: Option<f64>` (`b_eff`, `> 0.0`, default `0.025` m).
     * `CvnOptionC`: Full CVN transition curve $T_{28\text{J}}$ correlation per API 579-1 Para. 9F.4.3.2 Option C (Eq. 9F.74 $T_0 = T_{28\text{J}} - 79 + \sigma_{ysA}/9 - C_{V\text{-US}}/59 + \Delta T_0$, Eq. 9F.84 $K_{Jc}$). Fields: `t_28j_k: f64` (`t_28j`, `> 0.0`), `cv_us_j: Option<f64>` (`cv_us`, `> 0.0`; falls back to `WallinJ1mm::use_energy_j` if configured, else returns `FfsError::param("fad/cv_us", ...)`), `assessment_temp_k: f64` (`assessment_temp`, `> 0.0`), `prob: Option<f64>` (`toughness_prob`, default `0.05`), `b_eff_m: Option<f64>` (`b_eff`, `> 0.0`, default `0.025` m). Yield strength $\sigma_{ysA}$ in Eq. (9F.74) resolves from `FadConfig::sigma_ys` / crack-zone material initial yield (`> 0.0`).
     * `MasterCurve`: Direct ASTM E1921 / Eq. 9F.48 & Eq. 9F.84. Fields: `t0_k: f64` (`t_0`, `> 0.0`), `assessment_temp_k: f64` (`assessment_temp`, `> 0.0`), `prob: Option<f64>` (`toughness_prob`, default `0.05`), `b_eff_m: Option<f64>` (`b_eff`, `> 0.0`, default `0.025` m). Enforces `20 MPa·√m` lower-shelf floor, emits `ffs.master_curve.outside_e1921_window` warning when `T - T_0 < -50.0 K` or `T - T_0 > 50.0 K`.
   * Set `FadSummary::toughness_is_estimated = true` for `AsmeExemption`, `CvnOptionB`, and `CvnOptionC` (derived from exemption/CVN correlations), and `false` for `KMat`, `JIc`, and direct `MasterCurve`.
   * Add `UpperShelfCap` (`#[serde(tag = "type", rename_all = "snake_case")]`) with `Fixed { k_max_pa_sqrt_m: f64 }` (wire key `k_max`, `> 0.0`, default `220.0e6` Pa·√m) and `WallinJ1mm { use_energy_j: f64, lower_bound_5pct: bool }` (wire keys `use_energy`, `> 0.0`, and `lower_bound_5pct`, default `true`) per API 579-1 Para. 9F.4.4.2 Option A Eq. (9F.86)–(9F.90) ($J_{1\text{mm}} = 0.53 (C_{V\text{-US}})^{1.28}$ in Eq. 9F.88, $K_{\text{mat-US}} = \sqrt{0.7 J_{1\text{mm}} E / (1-\nu^2)}$ in Eq. 9F.90). Lock `FadConfig::upper_shelf_cap: Option<UpperShelfCap>` strictly: `None` defaults to `Fixed { k_max_pa_sqrt_m: 220.0e6 }` on Annex 9F transition models (`AsmeExemption`, `CvnOptionB`, `CvnOptionC`, `MasterCurve`) and is a no-op on `KMat` / `JIc` (keeping legacy `KMat > 220 MPa·√m` bit-identical); `Some(_)` paired with `KMat` / `JIc` returns `FfsError::param("fad/upper_shelf_cap", ...)`.

2. **Secondary Override, Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$, & Shared First-Crossing Solver (`crates/ffs_part9/src/fad/mod.rs`):**
   * Add `FadConfig::secondary_override: Option<SecondaryOverride>` with `mode: SecondaryMode` (`Additive | Partitioned`), `scaling: SecondaryScaling` (`Constant | ProportionalToLoadFactor`), `k_i_sr: f64` (finite; `>= 0.0` required under `Partitioned` so compressive residual stress is not silently credited into primary $K_I^P$), `sigma_ref_sr: f64` (finite `>= 0.0`), and `t_11_sr: Option<f64>` (finite).
   * Per API 579-1 Para. 9.4.3.2 Step 9, clamp negative secondary SIF under `Additive`: if $K_I^{SR} < 0.0$, set $K_I^{SR} = 0.0$, $\Phi = 1.0$, and emit `DiagnosticSeverity::Info` (`ffs.secondary.negative_k_clamped`).
   * Implement Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$ using `libm` primitives with smooth branches for $L_r < 10^{-9}$ and $L_r^{SR} < 10^{-9}$ (continuous at the threshold). Note that per API 579-1 Table 9.3, $\xi$ and $\Phi$ vary non-monotonically in $L_r^P$ (rising from `1.0` to `1.21–1.36` near $L_r^P \approx 0.7\text{–}0.8$, then falling toward `0.33` at $L_r^P = 1.5$), so $K_r(\lambda)$ can be non-monotonic under **both** `Constant` and `ProportionalToLoadFactor`.
   * Keep `pub fn reserve_factor(...)` unchanged for primary-only callers (`secondary_override.is_none()`). Whenever `secondary_override.is_some()` and effective $K_I^{SR} > 0.0$, route **both** `Constant` and `ProportionalToLoadFactor` (as well as `mat.rs` MPT sweeps) through one shared `pub(crate)` first-crossing solver:
     1. Evaluate $\lambda = 0$: if $K_r(0) > K_{r,\text{allow}}(0) + \text{ACCEPT\_TOL}$ (e.g., `Constant` secondary fracture at zero primary load), return `reserve_factor: None`, `acceptable: false`, `limiting_mode: LimitingMode::Fracture`.
     2. Determine $\lambda_{\max}$: `effective_lr_max / l_r` when $L_r > 0$, or `1.0 / (k_r_primary_unit)` (bracketed up to `1.0e6`) when $L_r = 0$.
     3. Scan `N = 64` uniform coarse samples over $[0, \lambda_{\max}]$ to find the **first** sub-interval $[\lambda_a, \lambda_b]$ where $g(\lambda) = \max(K_r(\lambda) - K_{r,\text{allow}}(\lambda L_r), \lambda L_r - L_{r,\max})$ crosses zero, then refine via 32 bisection iterations (`<= 96` total evaluations). If no crossing occurs before $\lambda_{\max}$ and $L_r > 0$, the point is `PlasticCollapse`-limited at $\lambda_{\max}$.

3. **Mixed-Mode $K_{\text{eff}}$, Level 3 Method A PSFs, Annex 9I Linear Integration, & Annex 9H Operator Ordering:**
   * **Mixed-mode $K_{\text{eff}}$ & `Partitioned` equation:** Opt-in `mixed_mode: bool` (default `false`). When `secondary_override` is present alongside `mixed_mode: true` and `method_a_psf`, extract unfactored primary $K_I^P = K_I^{\text{total}} - K_I^{SR}$ first (under `Partitioned`, clamping $\max(K_I^P, 0.0)$ inside the Mode-I term when $K_I^P < 0$ is not tensile), scale primary ($L_r \mapsto \text{psf}_p L_r$, $K_{I,II,III}^P \mapsto \text{psf}_p K_{I,II,III}^P$) and secondary ($K_I^{SR} \mapsto \text{psf}_{sr} K_I^{SR}$, $L_r^{SR} \mapsto \text{psf}_{sr} (\sigma_{\text{ref}}^{SR} / \sigma_{ys})$) before $\Phi$, divide toughness ($K_{\text{mat,eff}} = K_{\text{mat}} / \text{psf}_k$), and compute coplanar:
     $$K_{\text{eff}}(\lambda) = \sqrt{\left(\lambda\,\text{psf}_p K_I^P + \Phi(\lambda\,\text{psf}_p L_r,\ \lambda_{sr}\,\text{psf}_{sr} L_r^{SR})\,\text{psf}_{sr} K_I^{SR}\right)^2 + (\lambda\,\text{psf}_p K_{II}^P)^2 + \frac{(\lambda\,\text{psf}_p K_{III}^P)^2}{1 - \nu}}$$
     where $\lambda_{sr} = 1.0$ for `Constant` and $\lambda_{sr} = \lambda$ for `ProportionalToLoadFactor`, emitting `ffs.mixed_mode.nonzero_shear` (`Info`) when shear modes contribute. `method_a_psf` (`psf_p, psf_sr, psf_k >= 1.0`) is rejected with `FadOption::Option3`, and requires finite `sigma_ys > 0.0` (either on `FadConfig` or crack-zone material) whenever `sigma_ref_sr > 0.0`.
   * **`StationSelection::Annex9I` (Linear Front Averaging):** Fold `Annex9I` into `StationSelection` (`Governing | DomainId { domain_id } | Annex9I`). In `crates/engine/src/ffs.rs` (`group_domains_by_step`), sort `step_domains` geometrically by `s_position` when present (rejecting multi-front or discontinuous station sets) before accumulating `s_length`. Inside `crates/ffs_part9`:
     1. Reject `mixed_mode: true`, `FadOption::Option3`, $J$-based `KrSource`, or `KrSource::Auto` resolving to $K_J$.
     2. Sort active increment stations by finite `s_length`; reject `m < 2`, missing/non-finite `s_length`, or `total_len <= 0.0`.
     3. Apply `Partitioned` subtraction ($K_{I,i}^P = K_{I,i}^{\text{total}} - K_I^{SR}$) and clamp $\max(K_{I,i}, 0.0)$ per station before trapezoidal integration: $\bar{K}_I = \frac{1}{L}\sum_{i=0}^{m-2} \frac{K_{I,i}^+ + K_{I,i+1}^+}{2}(s_{i+1} - s_i)$ (and update [wave-a-ffs-part9-rfc.md](./wave-a-ffs-part9-rfc.md) to reflect linear trapezoidal integration per Eq. 9I.13–9I.14).
     4. Emit the averaged increment point on `FadPoint` with `domain_id: "annex9i_front"`, `l_r` from the governing `LrInput` (for `DirectLoadRatio`/`ReferenceStress`/`ReactionRatio`), `k_eff = Some(k_i_bar)`, `k_r` computed from $\bar{K}_I$, and `active_stations` / `active_verdict` referencing `"annex9i_front"`.
   * **Annex 9H (`ConstraintConfig::Api579Annex9H`) & `Annex9I` Combination:** Reject pairing with `KMat` / `JIc`. Under `Additive`, clamp secondary $T$-stress per Eq. (9H.6) ($t_{11,\text{sr,cap}} = \max(t_{11,\text{sr}}, -0.4\,\sigma_{ys})$) before adding to $t_{11,\text{mean},i}$; under `Partitioned`, use FEA total $t_{11,\text{mean},i}$ directly (emitting `Info` if `t_11_sr` was supplied). When `Annex9I` + `Api579Annex9H` are active together, require finite `t_11_mean` on all front stations (`FfsError::param`), take conservative `max_i(t_11_eff_i)` (emitting `Info` naming the governing `domain_id` and `t_11_mean`), compute $\Delta T_0 = T_{11,\text{eff}} / (10\text{ MPa/K})$ only for $T_{11,\text{eff}} < 0$ ($\Delta T_0 = 0$ otherwise), and clamp with `delta_t0_min_k` (`<= 0.0`) if supplied.

4. **Validation Split, `FadConfig::new`, & Deduplicating Diagnostic Sink:**
   * Split `FadConfig::validate()` (static invariants) from `resolve_fad_context()` (`Series`/`MaterialInput`-dependent rules).
   * Add `FadConfig::new(lr_input, toughness)` and `#[serde(default)]` on all new `FadConfig` fields; store provenance directly on `FadSummary` (`k_mat_uncapped: Option<f64>`, `delta_t0_k: Option<f64>` with `#[serde(rename = "delta_t0")]`) and `FadPoint` (`delta_t0_k: Option<f64>` renamed `delta_t0`, `phi_factor`, `k_r_primary`, `k_r_secondary`, all `skip_serializing_if = "Option::is_none"`).
   * Add `DiagnosticSeverity::Info` (`Error < Warning < Info`), update `ffs_panel.rs` (`draw_diagnostics`) and `crates/warp3d/src/check.rs` (explicit `DiagnosticSeverity::Warning` filter), bound `profile.rs`/`fad/mod.rs` sample ID lists to `MAX_SAMPLE_IDS = 10`, and finalize all `ffs_part9` + Layer 6 diagnostics via `finalize_diagnostics(&mut Vec<FfsDiagnostic>)`: deduplicate by `(severity, code)` keeping the first occurrence (station-level loops already aggregate IDs via `sample_ids()`), sort by `Error < Warning < Info`, and if count exceeds `MAX_DIAGNOSTICS = 100`, truncate to 99 entries and place `ffs.diagnostics_truncated` at index `MAX_DIAGNOSTICS - 1` (`99`).

### 4. Shared Front-State Kernel, Annex 9J MAT/MPT, & Engine/UI Wiring (PR A1/A2)

1. **`pub(crate)` Front-State Kernel (`crates/ffs_part9`):**
   * Factor `PreparedStationSet` + `aggregate_profiles(&FfsAssessmentInput)` and a slice-based `evaluate_front_state(stations: &[PreparedStation], ...)` returning a `Copy` diagnostic-flag struct + governing station index (`Option<usize>`) inside `crates/ffs_part9` as `pub(crate)` starting in PR A1 (no churn in PR A2 and no unnecessary public API export). Tier 3 callers (`evaluate()` and `mat::evaluate_mat()`) format `FfsDiagnostic` messages only outside inner solver loops.
   * To avoid recomputing `build_station_profiles_with_override()` on CSV export in `crates/engine/src/cmd/ffs.rs`, add `evaluate_step_ffs_with_profiles(...) -> Result<(FfsReport, Vec<StationProfile>), FfsError>` in `crates/engine/src/ffs.rs` (leaving `evaluate_step_ffs_with_elastic` unchanged for existing test callers).

2. **Annex 9J MAT/MPT Sweep (`crates/ffs_part9/src/mat.rs`, PR A2):**
   * Scope Wave A `MatConfig` to constant `sigma_ys` (since `crates/model/src/curves.rs` `TemperatureTable` / `TemperatureDependent` lacks `yield_stress(T)` in Wave A).
   * **Data Contracts:**
     * `MatConfig`: `t_min_k: f64` (`t_min`, `> 0.0`), `t_max_k: f64` (`t_max`, `>= t_min_k`), `n_points: usize` (`2..=100`, default `25`), `ref_pressure_pa: Option<f64>` (`ref_pressure`, `> 0.0`), `fad: FadConfig` (must use `FadOption::Option1`, `LrInput::ReferenceStress` or `LrInput::DirectLoadRatio`, and a temperature-dependent Annex 9F `ToughnessInput`).
     * `MatPointStatus`: `Converged | SecondaryFractureAtZeroLoad | LimitLoadGoverned | DidNotConverge`.
     * `MatPoint`: `temp_k: f64` (`temp`), `k_mat_pa_sqrt_m: f64` (`k_mat`), `k_mat_uncapped_pa_sqrt_m: Option<f64>` (`k_mat_uncapped`), `delta_t0_k: Option<f64>` (`delta_t0`), `max_load_factor: Option<f64>` (`max_load_factor`), `p_allow_pa: Option<f64>` (`p_allow`, equal to `max_load_factor * ref_pressure_pa`), `limiting_mode: LimitingMode`, `status: MatPointStatus`.
     * `MatReport`: `step: String`, `active_warp_step: usize`, `active_frame: Option<usize>`, `mat_k: Option<f64>` (`mat` — coldest `temp_k` along the sweep with `max_load_factor >= 1.0`, or `None` if never `>= 1.0`), `points: Vec<MatPoint>`, `diagnostics: Vec<FfsDiagnostic>`.
   * **Algorithm:** At each temperature $T_i = t_{\min} + i\,(t_{\max} - t_{\min}) / (n - 1)$, evaluate dynamic Annex 9H + Annex 9F toughness at $T_i$, hold `secondary_override` fixed across $\lambda$, reject zero primary driving force upfront with `ffs.mat.no_primary_load`, and solve $\lambda_{\max}(T_i)$ via `evaluate_front_state()`:
     * No secondary load: monotonic 32-step bisection over $[0, L_{r,\max}/L_{r,1}]$ (or $K_{\text{mat}}/K_{\text{eff}}^P$ bracket when $L_r = 0$).
     * Active secondary load: $\lambda = 0$ check (`SecondaryFractureAtZeroLoad` if unacceptable at $\lambda = 0$), else the shared 64-step coarse scan + 32-step bisection first-crossing solver; classify `LimitLoadGoverned` if acceptable across $[0, L_{r,\max}/L_{r,1}]$ without fracture crossing, `Converged` on fracture crossing, or `DidNotConverge` if solver fails to bracket.

3. **Layer 6 Command, Reply Conversion, CSV Schema, & Uniform UI (`results.ffs.mat`):**
   * `evaluate_step_mat(&Session, &MatRequest) -> Result<MatReport, FfsError>` requires a linear `Procedure::Static` step (or `NonlinearStatic` only when `step1_is_elastic` and operating strictly on Frame 1 / elastic reference, rejecting plastic EPFM increments where linear $\lambda$-scaling is invalid).
   * `ffs_panel.rs` runs `app.run("results.ffs.mat", params)` (no custom UI bypass) inside a `FadPanelTab { Fad, MatMpt }` switcher on `fad_body`, caches the unit-converted `MatReport` under `MatCacheKey { step, revision, results_stored, active_frame, units_label, params_fingerprint }` (mirroring `FfsCacheKey` including failed-attempt guard), renders deserialized values directly with `plot.units` labels without double-converting via `DisplaySystem`, and updates `apply_post_actions` to accept `export_cmd: &str` (`"results.ffs"` vs. `"results.ffs.mat"`).
   * `ffs_csv_table()` in `crates/engine/src/cmd/ffs.rs` appends provenance columns after `t_33_mean`: `k_mat_uncapped [<k_unit>]`, `delta_t0 [<temp_diff_unit>]`, `phi_factor`, `k_r_primary`, `k_r_secondary`.

## Alternatives Considered

### Alternative A: Single-PR Delivery with `StationProfile` Split Fields, Method D (`JRCurve`), CVN `tanh`, and Para. 9J.2.1 Flaws (Master Plan §3)

* **Pros:** Lands all remaining Part 9 analytical models and tearing hooks in one PR without revisiting Wave A later.
* **Cons:** Splitting `k_i_mean` and `t_11_mean` on `StationProfile` breaks seven downstream consumers (`engine`, `ui-egui`, tests); `JRCurve` and multi-point CVN `tanh` lack Wave A FEA producers; closed-form Para. 9J.2.1 / Annex 9B/9C flaw equations duplicate geometry handbooks inside a 3D FEA solver crate.
* **Reason for Rejection:** Rejected by author. Splitting Wave A into PR A1 (core Part 9 + V&V 10) and PR A2 (Annex 9J and Engine/UI wiring) preserves total `k_i_mean`/`t_11_mean` fields, reuses existing `s_length` and `t_33_mean`, and isolates unproduced Wave B/C features.

### Alternative B: Rewriting the 24 Existing Flat `FAD_CONFIG` Fields into Nested `Kind::Group` / `Kind::Variants`

* **Pros:** Gives old and new `results.ffs` parameters one uniform nested schema layout.
* **Cons:** `Session::execute` converts parameters (`units::convert_params`) and `run_ffs` validates (`schema::problems`, `schema::field_at`) strictly against `RESULTS_FFS`; restructuring existing flat keys requires a custom pre-normalizer and risks silent unit-conversion skips on existing scripts or duplicate UI widgets.
* **Reason for Rejection:** Rejected by author. Leaving the 24 existing flat `FAD_CONFIG` fields unchanged (extending `toughness_mode` + flat Annex 9F fields uniformly) and adding only new Wave A blocks (`upper_shelf_cap`, `constraint`, `method_a_psf`, `secondary_override`, `mat_sweep`) avoids pre-normalization complexity and preserves script compatibility.

### Alternative C: Embedding Annex 9J MAT/MPT Output Inside `results.ffs` or Bypassing `Session::execute` from `ffs_panel.rs`

* **Pros:** Merging into `results.ffs` exposes one command; bypassing `Session::execute` avoids recomputing on unit preset toggles.
* **Cons:** Merging overloads `FfsReport` and its CSV column layout; bypassing `Session::execute` duplicates `schema::problems` validation and `units::convert_params` in `ffs_panel.rs` and diverges from `FfsCacheKey`.
* **Reason for Rejection:** Rejected by author. A dedicated `results.ffs.mat` command called uniformly via `app.run("results.ffs.mat", params)` with `units_label` in `MatCacheKey` keeps one validation/unit-conversion lifecycle across CLI, MCP, and UI.

### Alternative D: Restricting `FadConfig::secondary_override` Solely to `Additive + Constant`

* **Pros:** Smaller `SecondaryOverride` type and fewer test combinations.
* **Cons:** Prevents assessments when the user has already solved a combined mechanical + thermal FEA step (`Partitioned`) or needs secondary loads scaled proportionally with load factor (`ProportionalToLoadFactor`).
* **Reason for Rejection:** Rejected by author. Retaining `Additive`/`Partitioned` and `Constant`/`ProportionalToLoadFactor` supports Wave A manual split workflows until Wave B introduces per-station `SecondaryPairing`.

### Alternative E: Keeping `Annex9IConfig` Separate from `StationSelection`

* **Pros:** Orthogonal toggle beside `station_mode`.
* **Cons:** Permits mutually exclusive combinations (`DomainId` + `Annex9I`) that must be caught at runtime rather than prevented by the type system.
* **Reason for Rejection:** Rejected by author. Folding `Annex9I` into `StationSelection` guarantees compile-time mutual exclusion against `DomainId`.

### Alternative F: Weibull $K_I^4$ Front Integration or Allowing `mixed_mode: true` under `StationSelection::Annex9I`

* **Pros:** $K_I^4$ reflects statistical weak-link scaling along non-uniform fronts, and averaging per-station $K_{\text{eff}}$ allows shear-active runs without changing `station_mode`.
* **Cons:** API 579-1 (2021) Annex 9I specifies Mode-I linear front averaging (Para. 9I.1.1, Eq. 9I.13–9I.14), so $K_I^4$ diverges from API 579-2 / PTB-14 benchmarks beyond `< 0.5%`, while averaging mixed-mode $K_{\text{eff}}$ can dilute localized $K_{II}/K_{III}$ peaks without code or V&V backing.
* **Reason for Rejection:** Rejected by author. Mode-I linear averaging (Eq. 9I.13–9I.14) and rejecting `mixed_mode: true` in `FadConfig::validate()` maintain API 579-1 parity, preserve localized shear conservatism, and remain backward-compatible (allowing mixed-mode Annex 9I to be added later without breaking existing inputs).

### Alternative G: Rejecting Simultaneous `StationSelection::Annex9I` + `ConstraintConfig::Api579Annex9H`

* **Pros:** Avoids selecting a single representative $T_{11}$ when $T$-stress varies across front stations.
* **Cons:** Violates API 579-1 (2021) Para. 9H.1.1 and Para. 9I.1.1, which explicitly define Annex 9I as a companion procedure to Annex 9H.
* **Reason for Rejection:** Rejected by author. Allowing the pair using conservative front-wide `max(t_11_eff)` (requiring finite `t_11_mean` across all stations and emitting an `Info` provenance diagnostic) follows Para. 9H.1.1 / 9I.1.1 without over-crediting constraint loss.

### Alternative H: Omitting `DiagnosticSeverity::Info` or Per-Code Deduplication

* **Pros:** Zero edits required in `ffs_panel.rs` or `crates/warp3d/src/check.rs`, or simpler append-only `push_diag`.
* **Cons:** Without `Info`, provenance notices mix into actionable engineering warnings; without `(severity, code)` deduplication, a 100-point MAT sweep or multi-station loop floods all 100 slots with one repeated warning and evicts distinct warnings.
* **Reason for Rejection:** Rejected by author. Adding `DiagnosticSeverity::Info` (`Error < Warning < Info`) with `(severity, code)` deduplication and priority sorting keeps warnings actionable and bounded.

### Alternative I: Celsius (`_c`) Internal SI Boundary, `t_27j_k`, or `RolfeNovak` Upper-Shelf Cap

* **Pros:** Avoids explicit K↔°C offset helpers in Annex 9F empirical fits; matches legacy Master Curve `T_27J` correlations.
* **Cons:** Breaks FieldCraft's Kelvin `Frame::Si` convention across `crates/model` and `crates/engine`, and diverges from API 579-1 (December 2021) Para. 9F.4.3.2 (`T_28J`) and Para. 9F.4.4.2 (`Fixed` / `WallinJ1mm`).
* **Reason for Rejection:** Rejected by author. Using Kelvin (`_k`) internally aligns with `Frame::Si`, and `t_28j_k` / `Fixed` / `WallinJ1mm` align with API 579-1 (December 2021).

### Alternative J: Supporting `Option2`, `Option3`, `ReactionRatio`, or `SigmaYsTable` in Wave A `mat_sweep`

* **Pros:** Broadens initial Annex 9J sweep combinations and adds temperature-dependent yield input.
* **Cons:** Annex 9J is defined at Level 2 (`Option1`), `MaterialInput::model_curve` lacks temperature dependence for `Option2`, `Option3`/`ReactionRatio` depend on fixed nonlinear FEA histories, and `SigmaYsTable` duplicates `crates/model/src/curves.rs` `TemperatureTable` without a Wave A model/UI producer.
* **Reason for Rejection:** Rejected by author. Limiting Wave A Annex 9J sweeps to `Option1`, `ReferenceStress` / `DirectLoadRatio`, primary-only $\lambda$-scaling, and constant `sigma_ys` prevents unphysical secondary scaling and duplicate curve contracts.

## Non-Functional Requirements

* **Determinism & `wasm32` UI Thread Budget:**
  * All non-IEEE-754 transcendental calls (`exp`, `ln`, `pow`, `tanh`) inside CPU result crates (`crates/ffs_part9`, `crates/engine`) must use `libm::` rather than `f64::` methods (`cargo xtask libm`).
  * Output-affecting collections must use deterministic ordering (`BTreeMap`, `BTreeSet`, sorted slices) with zero `HashMap` iteration order dependencies.
  * `evaluate_front_state()` operates on pre-extracted station slices without per-iteration `BTreeMap` or `Vec` allocations so worst-case MAT/MPT sweeps (`<= 100` temperatures × `<= 96` coarse+bisection evaluations) remain responsive on `wasm32-unknown-unknown`.
* **Safety, Bounds, & Layering (`#![deny(...)]`):**
  * Non-test code in all touched crates must enforce `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]` and zero `unsafe`.
  * External/script numeric inputs undergo finite and physical range checks (`t_k > 0.0` hard error, `< 73.15 K` warning, `sigma_ys > 0.0`, `psf >= 1.0`, `2 <= n_points <= 100`, `<= 32` bisection steps, `MAX_DIAGNOSTICS = 100`, `MAX_SAMPLE_IDS = 10`).
  * `crates/ffs_part9` keeps `Class::Standalone` (`xtask/src/layers.rs`) with zero workspace dependencies (`serde`, `serde_json`, `libm` only).
* **Backward Compatibility & Clean-Room Provenance:**
  * All additive `FadConfig` fields carry `#[serde(default)]`; existing 24 flat `FAD_CONFIG` schema keys, `KMat`/`JIc` evaluations, radial `pub fn reserve_factor(...)`, and `ffs_csv_table()` column prefixes must remain bit-identical.
  * Every empirical coefficient and equation must be derived from published API 579-1 / ASME FFS-1 (2021), API 579-2 / PTB-14 (2023), ASTM E1921, Wallin (2001, 2002), Heerens & Hellmann (2002), and Blanks (ASME PVP2025-151832) and cited in [verification.md](../verification.md).

## Risks & Mitigations

| Risk / Limit | Impact | Mitigation |
| :--- | :--- | :--- |
| **Non-monotonic $\Phi(L_r, L_r^{SR})$ under `Constant` or `ProportionalToLoadFactor`** | Plain bisection can skip an interior $\Phi$ peak (`g(λ) > 0`) and return an unconservative reserve factor or MPT. | Route all `secondary_override.is_some()` (effective $K_I^{SR} > 0$) evaluations through the shared 64-point coarse scan + 32-step local bisection first-crossing kernel. |
| **Compressive $K_I^{SR} < 0$ or $K_I^P < 0$ misclassified as fracture** | Negative `k_r` fails `reserve_factor()` with `LimitingMode::Fracture` and distorts `SecondaryFractureAtZeroLoad`. | Clamp $K_I^{SR} \leftarrow \max(K_I^{SR}, 0.0)$ per Para. 9.4.3.2 Step 9 (`Additive`), reject `k_i_sr < 0.0` under `Partitioned`, and clamp $\max(K_{I,i}^P, 0.0)$ before `Annex9I` / mixed-mode evaluation. |
| **Unordered domains or multi-crack mixes in `Annex9I` `s_length`** | Unsorted `focus_node` traversal corrupts `s_length` and integrates invalid front lengths. | Sort `step_domains` geometrically by `s_position` when present and reject discontinuous or multi-front sets in `crates/engine/src/ffs.rs` (`group_domains_by_step`). |
| **Curved-front `Annex9I` `s_length` vs. PTB-14 divergence `>= 0.5%`** | Linear arc-length integration could differ slightly from parametric $\phi$-weighted analytical benchmarks. | Gate curved-front parity in PR A1 PTB-14 V&V (`< 0.5%`), with fallback decision owned by PR A1 before merge. |
| **Plastic `NonlinearStatic` increment scaling in MAT/MPT** | Scaling nonlinear EPFM $K_J$ linearly with $\lambda$ violates Annex 9J Level 2 assumptions. | Restrict `evaluate_step_mat()` to `Procedure::Static` or verified elastic Step-1 increments (`step1_is_elastic`). |
| **Large `PreparedStationSet` / ring memory on `wasm32`** | Retaining `all_profiles` across thousands of front stations increases peak memory on CSV export. | Bound sample ID lists (`MAX_SAMPLE_IDS = 10`) and keep `PreparedStationSet` scoped strictly to the single `evaluate()` / CSV export call without long-lived UI retention. |

## Additional Resources

* Parent master plan: [api579_part9_completion_and_vv10_plan.md](./api579_part9_completion_and_vv10_plan.md) (§3 superseded for Wave A)
* Brainstorm brief: [wave-a-ffs-part9-rfc.md](./wave-a-ffs-part9-rfc.md)
* Architecture & layering spec: [architecture.md](../architecture.md)
* Verification policy & registry: [verification.md](../verification.md)
* Unit boundary specification: [units.md](../units.md)
* Published standards & benchmarks: API 579-1 / ASME FFS-1 (December 2021) Part 9 & Annexes 9F, 9H, 9I, 9J; API 579-2 / ASME PTB-14 (2023); ASTM E1921; Blanks, D. (2025), ASME PVP2025-151832; Heerens & Hellmann (2002), *Eng. Fract. Mech.* 69(4):421–449; Wallin (2001), *Eng. Fract. Mech.* 68(3):303–328; Wallin (2002), *Eng. Fract. Mech.* 69(4):451–481.

## Future Improvements

Deferred to PR A1b and Waves B–D per [Non-Goals](#non-goals) (CVN `tanh` regression, Level 3 Method D `JRCurve`, Wave B thermal/residual split-RHS + Annex 9D, Wave C EPP limit-load / 9G.4 / Annex 9E LBB, and Wave D Sec. 9.3.6 / 9.5.1).

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Changes are split across two sequential PRs (**PR A1**: core Part 9 library + `DiagnosticSeverity::Info` + `units::FFS` sync + V&V 10 gate; **PR A2**: Annex 9J MAT/MPT + Engine/UI integration) after rebasing local `warp3d/develop` (`83b3c18a`) onto `origin/warp3d/develop` (`08f4721c`) via `git rebase origin/warp3d/develop`.

### Target Files to Create/Modify

#### 1. `crates/ffs_part9/src/report.rs` (Modify — PR A1)

* **Type / Scope:** Core diagnostics, report fields, & error contract (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * Add `Info` after `Warning` in `DiagnosticSeverity` (`Error < Warning < Info`) so provenance notices stay separated from warnings without code- or string-based filtering in the UI.
  * Add `pub fn finalize_diagnostics(diags: &mut Vec<FfsDiagnostic>)` (and `push_diag` collecting all candidates unbounded until finalization, or bounded pre-dedup collection): deduplicate by `(severity, code)` preserving the first message, sort stably by `Error < Warning < Info`, and if more than `MAX_DIAGNOSTICS = 100` entries remain, truncate to `99` and push `FfsDiagnostic { severity: DiagnosticSeverity::Info, code: "ffs.diagnostics_truncated", ... }` at index `MAX_DIAGNOSTICS - 1` (`99`).

#### 2. `crates/ffs_part9/src/toughness.rs` (Modify — PR A1)

* **Type / Scope:** API 579-1 (2021) Annex 9F toughness & Annex 9H constraint module (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * Centralize `c_to_k` / `k_to_c` conversions (`273.15` only on lines annotated with `// unit-factors: API 579-1 Annex 9F empirical equation uses °C`), enforcing `> 0.0 K` (`FfsError::param`) and `< 73.15 K` (`ffs.temperature.below_73k` warning).
  * Add `Ucs66Curve { A, B, C, D }` (`#[serde(rename_all = "snake_case")]`) and extend `ToughnessInput` (`#[serde(tag = "type", rename_all = "snake_case")]`, `#[non_exhaustive]`):
    * `AsmeExemption { curve: Ucs66Curve, #[serde(default)] low_sulfur: bool, #[serde(rename = "assessment_temp")] assessment_temp_k: f64, #[serde(default, rename = "toughness_prob")] prob: Option<f64>, #[serde(default, rename = "b_eff")] b_eff_m: Option<f64> }` (Eq. 9F.54–9F.59; high-sulfur `> 0.01%` S Eq. 9F.57–9F.59 when `low_sulfur == false`, low-sulfur `<= 0.01%` S Eq. 9F.56 when `low_sulfur == true`; $\sigma_{ysA}$ from `FadConfig::sigma_ys` / material; default `b_eff_m = 0.025` m).
    * `CvnOptionB { #[serde(rename = "cvn")] cvn_j: f64, #[serde(rename = "test_temp")] test_temp_k: f64, #[serde(default, rename = "cvn_sigma_ys")] sigma_ys_pa: Option<f64>, #[serde(default, rename = "specimen_width")] specimen_width_m: Option<f64>, #[serde(rename = "assessment_temp")] assessment_temp_k: f64, #[serde(default, rename = "toughness_prob")] prob: Option<f64>, #[serde(default, rename = "b_eff")] b_eff_m: Option<f64> }` (Eq. 9F.60, 9F.62, 9F.68, 9F.70, 9F.74, 9F.84 + subsize Eq. 9F.13 with default `0.010` m; default `b_eff_m = 0.025` m).
    * `CvnOptionC { #[serde(rename = "t_28j")] t_28j_k: f64, #[serde(default, rename = "cv_us")] cv_us_j: Option<f64>, #[serde(rename = "assessment_temp")] assessment_temp_k: f64, #[serde(default, rename = "toughness_prob")] prob: Option<f64>, #[serde(default, rename = "b_eff")] b_eff_m: Option<f64> }` (Eq. 9F.74, 9F.84; $\sigma_{ysA}$ from `FadConfig::sigma_ys` / material; `cv_us_j` falls back to `WallinJ1mm::use_energy_j` or errors on `fad/cv_us`; default `b_eff_m = 0.025` m).
    * `MasterCurve { #[serde(rename = "t_0")] t0_k: f64, #[serde(rename = "assessment_temp")] assessment_temp_k: f64, #[serde(default, rename = "toughness_prob")] prob: Option<f64>, #[serde(default, rename = "b_eff")] b_eff_m: Option<f64> }` (Eq. 9F.48, 9F.84; default `b_eff_m = 0.025` m; `20 MPa·√m` floor; `ffs.master_curve.outside_e1921_window` outside `T - T_0 ∈ [-50 K, +50 K]`).
  * Add `UpperShelfCap` (`#[serde(tag = "type", rename_all = "snake_case")]`) with `Fixed { #[serde(rename = "k_max")] k_max_pa_sqrt_m: f64 }` (default `220.0e6`) and `WallinJ1mm { #[serde(rename = "use_energy")] use_energy_j: f64, #[serde(default = "default_true")] lower_bound_5pct: bool }` (Para. 9F.4.4.2 Option A Eq. 9F.86–9F.90). Under `FadConfig::upper_shelf_cap: Option<UpperShelfCap>`, `None` defaults to `Fixed(220 MPa·√m)` on Annex 9F models and is a no-op on `KMat`/`JIc`; `Some(_)` on `KMat`/`JIc` returns `FfsError::param("fad/upper_shelf_cap", ...)`.
  * Add `ConstraintConfig` (`#[serde(tag = "type", rename_all = "snake_case")]`, `#[non_exhaustive]`): `Api579Annex9H { #[serde(default, rename = "delta_t0_min")] delta_t0_min_k: Option<f64> }` (`<= 0.0`, Eq. 9H.8–9H.9 $\Delta T_0 = T_{11,\text{eff}} / (10\text{ MPa/K})$ only for $T_{11,\text{eff}} < 0$, and Eq. 9H.6 `t_11_sr.max(-0.4 * sigma_ys)` cap under `Additive`), rejecting `KMat` / `JIc` pairings.

#### 3. `crates/ffs_part9/src/fad/mod.rs` & `crates/ffs_part9/src/fad/curves.rs` (Modify — PR A1)

* **Type / Scope:** FAD evaluation, Sec. 9.4.3 $\Phi$, Method A PSFs, Annex 9I front averaging, & `pub(crate)` front kernel (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * Add `Annex9I` to `StationSelection` (`Governing | DomainId { domain_id } | Annex9I`).
  * Add `SecondaryMode` (`Additive | Partitioned`), `SecondaryScaling` (`Constant | ProportionalToLoadFactor`), `SecondaryOverride { mode, scaling, k_i_sr, sigma_ref_sr, t_11_sr: Option<f64>, flaw_size_m: Option<f64>, plane_strain: bool }` (when `flaw_size_m` is `Some(a)`, computes exact Eq. 9.12–9.14 $\Phi_0$; when `None`, falls back to $1 / f_{\text{Opt1}}(L_r^{SR})$ with `ffs.secondary.phi0_lr_sr_fallback`), `MethodAPsf { psf_p, psf_sr, psf_k }`, `mixed_mode: bool`, `upper_shelf_cap: Option<UpperShelfCap>`, `constraint: Option<ConstraintConfig>` (`#[serde(default)]` on all new `FadConfig` fields), and `FadConfig::new(lr_input, toughness)`.
  * Add optional provenance fields on `FadSummary` (`#[serde(default, skip_serializing_if = "Option::is_none")] k_mat_uncapped: Option<f64>`, `#[serde(default, skip_serializing_if = "Option::is_none", rename = "delta_t0")] delta_t0_k: Option<f64>`) and `FadPoint` (`#[serde(rename = "delta_t0")] delta_t0_k`, `phi_factor`, `k_r_primary`, `k_r_secondary`, all `Option<f64>` with `skip_serializing_if = "Option::is_none"`).
  * Factor `pub(crate) fn evaluate_front_state(...)` in PR A1 operating on `&[PreparedStation]` slices and returning a `Copy` diagnostic-signal struct + governing index so PR A2 `mat.rs` reuses it directly with zero `fad/mod.rs` rework.
  * Implement `FadConfig::validate()` and `resolve_fad_context()`, `StationSelection::Annex9I` (emitting `domain_id: "annex9i_front"` on `FadPoint` / `active_stations` / `active_verdict`), `Api579Annex9H` + `Annex9I` conservative `max_i(t_11_eff_i)` shift, `libm`-clean Sec. 9.4.3 $\Phi(L_r, L_r^{SR})$ (continuous at $10^{-9}$ cutoff, clamping $K_I^{SR} \leftarrow \max(K_I^{SR}, 0.0)$ with `ffs.secondary.negative_k_clamped` under `Additive` and rejecting `k_i_sr < 0.0` under `Partitioned`), coplanar mixed-mode $K_{\text{eff}}$ + `method_a_psf`, unchanged primary-only `pub fn reserve_factor(...)`, shared `pub(crate)` 64-scan + 32-bisection first-crossing solver for all `secondary_override.is_some()` paths, and `MAX_SAMPLE_IDS = 10` bounds on `nonpositive_k_ids`.

#### 4. `crates/ffs_part9/src/profile.rs` & `crates/ffs_part9/src/input.rs` (Modify — PR A1)

* **Type / Scope:** Input contracts & station profile aggregation (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * Bound `clamped_ids`, `insufficient_ids`, and `nonpositive_j_ids` in `build_station_profiles()` to `MAX_SAMPLE_IDS = 10` (plus overflow count).
  * Expose `pub(crate) struct PreparedStationSet` (retaining `all_profiles: Vec<StationProfile>` and numeric `PreparedStation` slices) via `pub(crate) fn aggregate_profiles(...)` in PR A1 so `evaluate()` can return `all_profiles` for CSV reuse in `cmd/ffs.rs`.

#### 5. `crates/ffs_part9/src/mat.rs` (Create — PR A2)

* **Type / Scope:** Annex 9J MAT & MPT temperature-pressure sweep kernel (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * Define `MatConfig`, `MatPoint`, `MatPointStatus` (`Converged`, `SecondaryFractureAtZeroLoad`, `LimitLoadGoverned`, `DidNotConverge`), and `MatReport` (constant `sigma_ys` only; no bespoke `SigmaYsTable`).
  * Implement `pub fn evaluate_mat(input: &FfsAssessmentInput, config: &MatConfig) -> Result<MatReport, FfsError>` validating `FadOption::Option1`, `ReferenceStress` or `DirectLoadRatio`, temperature-dependent Annex 9F toughness, `2 <= n_points <= 100`, `t_min_k <= t_max_k`, and nonzero primary driving force (`ffs.mat.no_primary_load`). Reuse `pub(crate)` `aggregate_profiles()`, `evaluate_front_state()`, and the shared first-crossing solver; compute `p_allow = ref_pressure * max_load_factor` and `mat_k` (coldest swept `temp_k` where `max_load_factor >= 1.0`).

#### 6. `crates/ffs_part9/src/lib.rs` (Modify — PR A1 & PR A2)

* **Type / Scope:** Public crate facade (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * **PR A1:** Re-export Annex 9F (`Ucs66Curve`, `ToughnessInput`, `UpperShelfCap`), Annex 9H (`ConstraintConfig`), Method A (`MethodAPsf`), `SecondaryMode`, `SecondaryScaling`, `SecondaryOverride`, `DiagnosticSeverity::Info`, and finalize all `evaluate()` diagnostics via `finalize_diagnostics(&mut report.diagnostics)`. Keep `PreparedStationSet`, `aggregate_profiles`, and `evaluate_front_state` `pub(crate)`.
  * **PR A2:** Add `pub mod mat;` and re-export `mat::{MatConfig, MatPoint, MatPointStatus, MatReport, evaluate_mat}`.

#### 7. `crates/ffs_part9/tests/ffs_tests.rs` & `crates/ffs_part9/tests/vv10_part9.rs` (Modify / Create — PR A1 & PR A2)

* **Type / Scope:** Unit tests & ASME V&V 10 code/experimental gate (`crates/ffs_part9`).
* **Proposed Changes & Rationale:**
  * **PR A1:** Update existing `FadConfig { ... }` literals in `ffs_tests.rs` (including the 4th literal in `finite_strain_auto_kr_source_rejects_and_kj_plane_strain_succeeds` from `08f4721c`) to `FadConfig::new(...)`. Add unit tests for Kelvin `_k` wire keys, `< 73.15 K` / `<= 0.0 K` guards, Annex 9F variants (`AsmeExemption` low/high sulfur, `CvnOptionB` single-T + subsize, `CvnOptionC` $T_{28\text{J}}$, `MasterCurve` E1921 bounds), `UpperShelfCap` (`Fixed` skipped on `KMat`/`JIc`, `WallinJ1mm` Eq. 9F.86–9F.90), $\Phi(L_r, L_r^{SR})$ non-monotonicity under both `Constant` and `ProportionalToLoadFactor`, Para. 9.4.3.2 Step 9 clamping, `Annex9I` + `Api579Annex9H`, `method_a_psf` + mixed-mode, and `finalize_diagnostics` index `99` truncation.
  * **PR A1 `vv10_part9.rs`:** Assert `< 0.5%` accuracy against API 579-2 / PTB-14 (2023) Part 9 Examples 9.10A–D (CVN Options B/C), UCS-66 Exemption + Master Curve examples, Annex 9H/9I examples, and Blanks (ASME PVP2025-151832: $-10.5\text{ MPa} \to -1.1\text{ }^\circ\text{C}$); verify deterministic cross-run bit-equality; and validate Euro Fracture Toughness Dataset (Heerens & Hellmann 2002 / Wallin 2002) empirical 5%/50%/95% failure-probability bounds (counting fracture points falling below 5%, median, and 95% curves within binomial 95% confidence bounds) and 12.5–100 mm size scaling (`B_eff` ratio within `< 0.5%` of `(12.5 / 100)^(1/4)` scaling).
  * **PR A2:** Add Annex 9J unit tests and PTB-14 Annex 9J Example MAT/MPT validation (`< 0.5%` on $K_{\text{mat}}(T)$ and $\lambda_{\max}(T)$).

#### 8. `crates/warp3d/src/check.rs` & Downstream `FadConfig` Tests (`crates/warp3d/tests/fracture_benchmarks.rs`, `crates/warp3d/tests/vv10/tier2_plate_surface.rs`) (Modify — PR A1)

* **Type / Scope:** WARP3D pre-flight check & fracture test literals (`crates/warp3d`).
* **Proposed Changes & Rationale:**
  * In `crates/warp3d/src/check.rs`, change `DiagnosticList::finish` warning count from `self.0.len().saturating_sub(errors)` to filtering explicitly on `d.severity == DiagnosticSeverity::Warning`, and add a unit test verifying `DiagnosticSeverity::Info` neither increments `warnings` nor breaks `Error < Warning` ordering.
  * Update all `FadConfig { ... }` struct literals in `fracture_benchmarks.rs` and `tier2_plate_surface.rs` to `FadConfig::new(...)` (`..FadConfig::new(...)`).

#### 9. `crates/engine/src/units.rs`, `crates/engine/src/schema.rs`, & `crates/engine/src/cmd/forms.rs` (Modify — PR A1 & PR A2)

* **Type / Scope:** Engine dimension taxonomy, command forms, and unit boundary (`crates/engine`).
* **Proposed Changes & Rationale:**
  * **PR A1 (`units.rs`):** Add `("/fad/k_mat_uncapped", Dim::StressIntensity)`, `("/fad/delta_t0", Dim::TemperatureDifference)`, and `("/fad/trajectory/*/delta_t0", Dim::TemperatureDifference)`, `("/fad/active_stations/*/delta_t0", Dim::TemperatureDifference)`, `("/fad/active_verdict/delta_t0", Dim::TemperatureDifference)` to `units::FFS` so `results.ffs` replies never leak raw SI alongside display-unit fields.
  * **PR A2 (`schema.rs`, `cmd/forms.rs`, `units.rs`):**
    * `schema.rs`: Add `Dim::Joule` (`Some(Quantity::Energy)` in `quantity()`, `Some("J")` in `fixed()`, `"energy"` in `name()`, `Some("J")` in `unit()`) with unit tests mirroring `Dim::Degree`.
    * `cmd/forms.rs`: Keep all 24 existing flat `FAD_CONFIG` fields intact; extend `toughness_mode` choices (`asme_exemption`, `cvn_option_b`, `cvn_option_c`, `master_curve`) with flat Annex 9F fields (`ucs_curve`, `low_sulfur`, `assessment_temp` via `num(..., D::Temperature)`, `cvn` via `above_zero(..., D::Joule)`, `test_temp` via `num(..., D::Temperature)`, `cvn_sigma_ys` via `above_zero(..., D::Stress)`, `specimen_width` via `range(..., D::Length, ...)`, `t_28j` via `num(..., D::Temperature)`, `cv_us` via `above_zero(..., D::Joule)`, `t_0` via `num(..., D::Temperature)`, `toughness_prob`, `b_eff`), add `mixed_mode` flag and `"annex9i"` to `station_mode`, and append `Kind::Variants` / `Kind::Group` blocks (`upper_shelf_cap`, `constraint`, `method_a_psf`, `secondary_override`) using `D::TemperatureDifference` for `delta_t0_min` and `D::Joule` for `use_energy`. Add `RESULTS_FFS_MAT` (`step`, `frame`, `domain_id`, `exclude_inner_rings`, `fad` group, `mat_sweep` group `{ t_min: num(D::Temperature), t_max: num(D::Temperature), n_points: int(2..=100), ref_pressure: above_zero(D::Stress) }`, `path`).
    * `units.rs`: Move `("results.ffs", FFS)` out of `GEOMETRY_REPLIES` into `REPLIES` alongside `("results.ffs.mat", FFS_MAT)` where `FFS_MAT` maps `"/mat"` (`Dim::Temperature`), `"/points/*/temp"` (`Dim::Temperature`), `"/points/*/k_mat"` and `"/points/*/k_mat_uncapped"` (`Dim::StressIntensity`), `"/points/*/delta_t0"` (`Dim::TemperatureDifference`), and `"/points/*/p_allow"` (`Dim::Stress`), with round-trip tests across `Preset::ALL`.

#### 10. `crates/engine/src/ffs.rs`, `crates/engine/src/cmd/ffs.rs`, `crates/engine/src/cmd/ffs_mat.rs`, `crates/engine/src/cmd/mod.rs`, & `crates/engine/src/catalogue.rs` (Modify / Create — PR A1 & PR A2)

* **Type / Scope:** Layer 6 FFS/MAT orchestration, command handlers, and catalogue registration (`crates/engine`).
* **Proposed Changes & Rationale:**
  * **PR A1 (`ffs.rs`, `cmd/ffs.rs`):** Sort `step_domains` in `group_domains_by_step()` by `s_position` when present and reject discontinuous/multi-front mixes; update `parse_fad_config()` for `FadConfig::new(...)`; finalize Layer 6 + `ffs_part9` diagnostics through `finalize_diagnostics()`.
  * **PR A2 (`ffs.rs`, `cmd/ffs.rs`, `cmd/ffs_mat.rs`, `cmd/mod.rs`, `catalogue.rs`):**
    * `ffs.rs`: Add `evaluate_step_ffs_with_profiles(...) -> Result<(FfsReport, Vec<StationProfile>), FfsError>` (so `cmd/ffs.rs` reuses `all_profiles` on CSV export without re-running `build_station_profiles_with_override()`), and add `MatRequest` + `pub fn evaluate_step_mat(&Session, &MatRequest) -> Result<MatReport, FfsError>` enforcing `Procedure::Static` or verified elastic Step-1 increments (`step1_is_elastic`).
    * `cmd/ffs.rs`: Extend `ALLOWED_FAD_KEYS` and `parse_fad_config()` for Annex 9F toughness fields and nested `upper_shelf_cap` / `constraint` / `method_a_psf` / `secondary_override` blocks (mapping all invalid paths to exact `fad/<subkey>` `EngineError::Param` paths for `results_ffs_hostile_params_resolve_via_field_at`); append `k_mat_uncapped [<k_unit>]`, `delta_t0 [<temp_diff_unit>]`, `phi_factor`, `k_r_primary`, `k_r_secondary` after `t_33_mean` in `ffs_csv_table()` and update the `ends_with` assertion.
    * `cmd/ffs_mat.rs` (Create) & `cmd/mod.rs`: Implement `FFS_MAT` (`results.ffs.mat`, `form: Some(super::forms::RESULTS_FFS_MAT)`, delegating to `ffs::evaluate_step_mat()` and writing RFC 4180 CSV with columns `step,warp_step,increment,temp [<temp_unit>],k_mat [<k_unit>],k_mat_uncapped [<k_unit>],delta_t0 [<temp_diff_unit>],max_load_factor,p_allow [<p_unit>],limiting_mode,status`), and register `ffs_mat::FFS_MAT` in `pub static ALL: &[CommandSpec]` (`crates/engine/src/cmd/mod.rs`). Add `results.ffs.mat` unit, `field_at` hostile-param, and `Preset::ALL` conversion tests.
    * `catalogue.rs`: Add `"results.ffs.mat"` to `results.xy`'s `more` slice so `every_command_is_claimed_and_every_ready_entry_runs_a_command` passes.
    * **Oracle policy (`tests/oracle/`):** `crates/ffs_part9` is `Class::Standalone` with deterministic V&V 10 benchmarks verified directly in `vv10_part9.rs`; note in PR A2 whether a scripted `results.ffs.mat` oracle fixture is added under `tests/oracle/` or explicitly exempted in [verification.md](../verification.md) (running `cargo xtask oracle` if `docs/oracle.md` changes).

#### 11. `crates/ui-egui/src/ffs_panel.rs`, `crates/ui-egui/src/lib.rs`, & `crates/ui-egui/src/reply.rs` (Modify — PR A1 & PR A2)

* **Type / Scope:** Dockable FFS/FAD & MAT/MPT UI panel, reply formatting, and panel routing (`crates/ui-egui`).
* **Proposed Changes & Rationale:**
  * **PR A1 (`ffs_panel.rs`):** Add `DiagnosticSeverity::Info` arm in `draw_diagnostics` using neutral/secondary text color (`t.text_dim`) so exhaustive matching compiles and `Info` notices do not look like warnings.
  * **PR A2 (`ffs_panel.rs`, `lib.rs`, `reply.rs`):**
    * `lib.rs`: Add `"results.ffs.mat"` to `in_panel` alongside `"results.ffs"` so MAT/MPT commands do not open generic reply cards when the panel is active.
    * `reply.rs`: Add `"results.ffs.mat"` `summary_in` and `done` status-line arms.
    * `ffs_panel.rs`: Add progressive Wave A controls in `fad_body` (Annex 9F toughness selector + fields, `UpperShelfCap`, `Api579Annex9H`, `Annex9I`, `mixed_mode`, `method_a_psf`, `secondary_override`, sub-zero temperature input buffers) and a `FadPanelTab { Fad, MatMpt }` tab bar inside `fad_body`. When `MatMpt` is active, evaluate via `app.run("results.ffs.mat", params)` cached under `MatCacheKey { step, revision, results_stored, active_frame, units_label, params_fingerprint }` (including failed-attempt guard), render deserialized display-unit `MatReport` values directly with `plot.units` axis/unit labels (no second `DisplaySystem` conversion), label the solved step/increment being scaled, and update `apply_post_actions` with an `export_cmd: &str` parameter (`"results.ffs"` vs. `"results.ffs.mat"`).

#### 12. `docs/verification.md`, `docs/units.md`, `docs/features.md`, & `docs/designs/api579_part9_completion_and_vv10_plan.md` (Modify — PR A1 & PR A2)

* **Type / Scope:** Clean-room citations, unit-boundary policy, command catalogue, and parent roadmap sync (`docs/`).
* **Proposed Changes & Rationale:**
  * **PR A1 (`docs/verification.md`):** Document clean-room API 579-1 (2021) / API 579-2 / PTB-14 (2023), Blanks (ASME PVP2025-151832), Wallin (2001/2002), Heerens & Hellmann (2002), and Euro Fracture Toughness Dataset citations and V&V 10 results.
  * **PR A2 (`docs/units.md`, `docs/features.md`, `docs/designs/api579_part9_completion_and_vv10_plan.md`, `docs/designs/wave-a-ffs-part9-rfc.md`):** Update `docs/units.md` for `Dim::Joule` alongside `Dim::Degree` and `// unit-factors:` empirical usage; regenerate `docs/features.md` via `cargo run -p fieldcraft-cli -- features > docs/features.md` (`catalogue::tests::features_page_is_current`); mark Wave A complete in §3 of `api579_part9_completion_and_vv10_plan.md` while recording deferred Wave A/C items (CVN `tanh`, Method D `JRCurve`, `StationProfile` split fields); and update `wave-a-ffs-part9-rfc.md` Annex 9I wording from `K_I^4` to linear trapezoidal integration.

### Verification Plan

* **Workspace Sync & Baseline Hygiene:**
  * Rebase local `warp3d/develop` (`83b3c18a`) onto `origin/warp3d/develop` (`08f4721c`) before branching PR A1; rebase PR A2 onto PR A1 (or `origin/warp3d/develop` after merge) and fold fixups with `git rebase -i --autosquash` (no standalone fmt/clippy commits).
* **Architecture, Determinism, & Unit-Boundary Checks (PR A1 & PR A2):**
  * `cargo xtask layers` (verifies `ffs_part9` stays `Class::Standalone`).
  * `cargo xtask libm` (verifies zero `f64::` transcendental calls in CPU result crates).
  * `cargo xtask unit-factors` (verifies all flagged float literals outside `crates/model/src/units/` carry documented `// unit-factors:` annotations).
  * `cargo xtask wasm` (verifies `wasm32-unknown-unknown` compatibility below `apps`).
* **Formatting & Static Analysis:**
  * `cargo fmt --all -- --check`
  * `cargo clippy -p ffs_part9 -p fieldcraft-engine -p fieldcraft-warp3d -p fieldcraft-ui-egui --all-targets -- -D warnings`
* **Unit, Integration, & V&V 10 Test Suites:**
  * **PR A1:** `cargo test -p ffs_part9`, `cargo test -p fieldcraft-engine --test crack_ffs_e2e`, `cargo test -p fieldcraft-engine --lib cmd::ffs`, `cargo test -p fieldcraft-warp3d --lib`, and `cargo test -p fieldcraft-ui-egui --lib ffs_panel` — verifying `< 0.5%` code parity against API 579-2 / PTB-14 (2023) Examples 9.10A–D and Blanks (ASME PVP2025-151832), cross-run bit-identical determinism, and Euro Fracture Toughness Dataset empirical 5%/50%/95% coverage + 12.5–100 mm size scaling (`< 0.5%` of `B_eff^(1/4)` scaling).
  * **PR A2:** Full targeted suites above plus `results.ffs.mat` unit/hostile-param/reply-conversion tests (`cargo test -p fieldcraft-engine --lib`), `MatCacheKey` / UI panel tests (`cargo test -p fieldcraft-ui-egui --lib`), PTB-14 Annex 9J sweep validation (`< 0.5%` in `cargo test -p ffs_part9`), and `cargo run -p fieldcraft-cli -- features > docs/features.md` checked via `catalogue::tests::features_page_is_current`.

--------------------------------------------------------------------------------

*Drafted with EGM*
