# PR 9: Standalone API 579-1 Part 9 Crate, Native Fracture Consolidation, and Optional WARP3D Gating

*   **Author:** ExMonsterJoker (`ex.monster.joker@gmail.com`)
*   **Status:** Ready for Implementation (Rev. 5)
*   **Date:** 2026-12-12

## Overview

This design defines Milestone 1 (PR 9) on `ExMonsterJoker/fieldcraft-WARP3D` (`warp3d/develop`, branched from `577304d9`). It separates pure-Rust native 3D fracture execution and API 579-1 Part 9 Fitness-for-Service (FFS) evaluation from the optional external WARP3D adapter without changing Layer 0 (`crates/model`), Layer 4 (`crates/doc`), or Layer 5 (`crates/io`), while keeping the FFS architecture cleanly decoupled for a future SolidCraft-style plugin system.

PR 9 delivers three structural changes:

1. **Extract `crates/ffs_part9` (package `ffs_part9`):** Create a zero-workspace-dependency, `Class::Standalone`, `libm`-deterministic, `wasm32`-clean crate for API 579-1 Part 9 Level 3 assessments (Options 1, 2, and 3) built on a solver-neutral `DrivingForceSeries` spine and composable `Option<...>` assessment blocks so future Part 9 capabilities (Annex 9G constraint-modified FAD, Annex 9E/9H secondary/residual stress $\Phi$, Annex 9F Master Curve / CVN toughness, Annex 9C $\sigma_{\text{ref}}$, ductile tearing $J\text{-}R$, and fatigue $da/dN$) plug in without breaking existing contracts. PR 9 absorbs the pending uncommitted `ffs.rs` / `cmd/ffs.rs` improvements (`k_r_elastic`, `k_r_epfm`, `f_opt3`, filtering non-converged/cutback frame records without discarding valid unloading/hold increments) and uses a Layer 6 adapter in `crates/engine/src/ffs.rs` (~300–400 LOC) to preserve existing `results.ffs` and CSV outputs.
2. **Consolidate pure fracture contracts into `crates/fracture_engine`, move native runner to `crates/engine`, and simplify backend routing:** Move crack-front ordering (`order_crack_front`, `resolve_crack_normal_and_symmetry`) and solver-neutral fracture DTOs (`CrackFrontSpec`, `DomainIntegralResult`, `RingIntegral`, `InteractionStressState`, `CrackFunctionType`) out of `crates/warp3d` into Layer 2 `crates/fracture_engine` — keeping `crates/fracture_engine` 100% solver-free (`dev-dependencies` only, no `native-runner` Cargo feature) so it remains 1:1 syncable with `ExMonsterJoker/WARP3D-RUST` and `crates/fracture_engine/EGM.md`. Move `native_runner.rs` (including the pending `detect_crack_face_loads` bore-wall fix) plus a lazy `StaticSnapshot` adapter into `crates/engine/src/native_fracture.rs`. Hard-remove the unreleased `"native_fracture"` backend name so `backend: "native"` runs fracture only when explicitly requested (`crack_front` provided or `auto_crack_front: true` passed), failing fast on thermal loads/BCs/`InitialField::Temperature` or active `imperfection`.
3. **Gate `crates/warp3d` behind a default-on `warp3d` feature and align UI/form behavior:** Make `fieldcraft-warp3d` optional on `fieldcraft-engine` (default-on), keep `runner.rs` non-`wasm32`, expose lightweight `#[cfg(not(feature = "warp3d"))]` stubs in `crates/engine` only for the active `ui-egui` status/note surface (gating `warp3d.check` and `warp3d_check_preview` types behind `warp3d`), update `ui-egui` Solve forms to preserve `crack_front` on backend switch and pre-fill `auto_crack_front: true` only when `crack_front` exists without thermal/`Tet10` blockers, and consolidate `crates/ui-egui/src/ffs_panel.rs`'s three `fieldcraft_engine::ffs` pre-queries into a single read-only `FfsPanelContext` helper ahead of future plugin extraction.

Milestones 2 (PR 10: pipe presets, `Session::crack_metadata`, body-tagged idempotent `mesh.crack`, targeted Annex 9C, `relax.rs` guard, headless `a/t` sweeps), 3A (`Hex20`-in-`Tet10` `Tie` verification spike), 3B (conditional conformal `Orange` transition templates), and 4 (`Local CAD` B-rep workflow) are deferred to separate design documents.

## The Problem

Analysts and contributors working on `warp3d/develop` hit four structural problems that block upstream optionality, WASM portability, clean Part 9 evolution, and future plugin migration:

1. **Pure-Rust fracture execution and API 579-1 math are coupled to `crates/warp3d`:** Today `native_runner.rs`, `order_crack_front`, neutral fracture DTOs (`CrackFrontSpec`, `DomainIntegralResult`, `RingIntegral`, `InteractionStressState`, `CrackFunctionType`), and all API 579-1 FAD calculations (`ffs.rs`) live inside `crates/warp3d`. `crates/warp3d/src/ffs.rs` imports `StaticResult` (`crates/solver`), `Plastic`/`HardeningPoint` (`crates/model`), and `DiagnosticSeverity` (`crates/warp3d/src/check.rs`), while 11 files in `crates/engine/src/` import `fieldcraft_warp3d` directly. Disabling WARP3D or targeting `wasm32-unknown-unknown` breaks native fracture and FFS evaluation, and Part 9 math cannot be tested or extracted independently.
2. **Leaky three-backend UX and bugs in the native fracture solve path:** Exposing `"native_fracture"` as a third `backend` value forces users to switch backend names just to collect domain integrals from the native solver. The current path in `crates/engine/src/cmd/solve.rs` also bypasses `solve_nonlinear_chain` (`continues_from` step chaining), leaves `s.results_view` uninitialized when empty on `run_nonlinear`, clones the entire `Model` to push linear `Procedure::Static {}` steps through `solve_nonlinear_with`, and labels fracture diagnostics as `"WARP3D fracture results"` (including in `crates/ui-egui/src/ffs_panel.rs:741`, `crates/engine/src/cmd/ffs.rs`, `crates/engine/src/cmd/file.rs:635`, and `crates/engine/src/cmd/results.rs:1312,1323`) even when WARP3D did not run.
3. **Missing Part 9 determinism checks:** `crates/warp3d/src/ffs.rs` calls OS-dependent `f64::powf` (for example in Ramberg-Osgood evaluation) rather than `libm`, which violates FieldCraft's bit-identical CPU determinism rule (`cargo xtask libm`).
4. **No feature boundary around external WARP3D tooling and leaky UI host calls:** `crates/engine` and `crates/ui-egui` call WARP3D helpers (`warp3d_binary_status`, `warp3d_check_preview`, `warp3d_quick_note`, `effective_structural_backend`, `session.warp3d_bin`) unconditionally, preventing `cargo check -p fieldcraft-engine --no-default-features`. In addition, `ffs_panel.rs` bypasses a single context boundary by calling `fieldcraft_engine::ffs::{material_defaults, reaction_bc_sets, elastic_reference_steps}` separately (`ffs_panel.rs:766-768`), which adds friction for a future plugin boundary.

## Goals

*   **Standalone, expansion-ready `crates/ffs_part9` (`ffs_part9`) with full `results.ffs` parity:**
    *   Register `ffs_part9` as `Class::Standalone` in `xtask/src/layers.rs` (zero workspace dependencies, own 2-variant `KinematicsMode { SmallStrain, FiniteStrain }`, own `DiagnosticSeverity`) and in `xtask/src/libm_calls.rs` `CPU_CRATES`.
    *   Accept a pure SI `DrivingForceSeries` / `FfsAssessmentInput` that carries every field required for existing `FfsReport` and `results.ffs` / CSV output (`t_11` and `t_33` per ring, `domain_id`, `front_nodes`, `focus_node`, `s_norm`, `s_length`, `interaction_stress_state`, `frame_index`, `domains_truncated`, `step1_is_elastic`, reaction truncation and MPC warning flags, pre-extracted `StressStrainCurve` hardening points, Option 3 Mode A `ElasticPairing` metadata, plus absorbed `k_r_elastic`, `k_r_epfm`, `f_opt3`, and non-converged/cutback frame filtering without dropping unloading/hold frames).
    *   Use solver-neutral Rust field names inside `ffs_part9` (`increment: usize` with `#[serde(rename = "warp_step")]` at the JSON boundary on `IncrementSample`, `StationProfile`, `StepStationPoint`, and `EvaluatedStep`; on `FadPoint`, which already has both `warp_step` and `increment`, name the step number `step_number` with `#[serde(rename = "warp_step")]` alongside `increment`), include `#[serde(default)] pub toughness_is_estimated: bool` on `FadSummary`, and mark extensible enums (`ToughnessInput`, `LrInput`, `FadOption`) `#[non_exhaustive]`.
    *   Structure `FfsAssessmentInput` and `FfsReport` with composable optional blocks (`#[serde(default, skip_serializing_if = "Option::is_none")]`) so future Part 9 modules (Annex 9G constraint, Annex 9E/9H secondary/residual stress $\Phi$, Annex 9F Master Curve/CVN, Annex 9C $\sigma_{\text{ref}}$, Level 3 $J\text{-}R$ tearing, and fatigue $da/dN$) add cleanly without breaking `DrivingForceSeries` or existing JSON consumers.
    *   Migrate Options 1, 2, and 3 (`RambergOsgood`, `Bilinear`, `Table`) from `crates/warp3d/src/ffs.rs` using `libm::{pow, exp, log}` and `unit-factors`-clean SI constants.
    *   Keep `crates/engine/src/ffs.rs` as the Layer 6 adapter (~300–400 LOC) that translates `Model` defaults, hardening curves, frame alignment, and reactions into `ffs_part9`, exposes `FfsPanelContext`, and keeps any new `results.ffs` JSON fields strictly additive and optional.
*   **Pure Layer 2 fracture consolidation in `crates/fracture_engine` + native runner in `crates/engine`:**
    *   Move `order_crack_front` / `resolve_crack_normal_and_symmetry` (with `allow_wedge6: bool` and the ~25-line `wedge6` edge check from `crates/warp3d/src/wedge6.rs`) and solver-neutral DTOs (`CrackFrontSpec`, `DomainIntegralResult`, `RingIntegral`, `InteractionStressState`, `CrackFunctionType`) from `crates/warp3d` into `crates/fracture_engine` (re-exporting them from `crates/warp3d` when enabled). Define `DiagnosticSeverity` solely in `crates/ffs_part9` and let `fieldcraft-warp3d` depend on `ffs_part9` (`Class::Standalone`) so `warp3d::check` re-exports the exact same `DiagnosticSeverity` type with zero mismatch.
    *   Keep `crates/fracture_engine` 100% solver-free (`fieldcraft-solver` stays in `[dev-dependencies]` only, no `native-runner` Cargo feature), preserving 1:1 syncability with `ExMonsterJoker/WARP3D-RUST` and `crates/fracture_engine/EGM.md`.
    *   Move `native_runner.rs` (including the pending bore-wall `detect_crack_face_loads` fix) into `crates/engine/src/native_fracture.rs`.
    *   Rename `Warp3dFractureData` to `FractureData` and replace hardcoded `"WARP3D fracture results"` diagnostics and UI copy in `cmd/ffs.rs`, `cmd/file.rs`, `cmd/forms.rs`, `cmd/results.rs`, `lib.rs`, and `crates/ui-egui/src/{ffs_panel.rs, files.rs}` with backend-neutral wording.
*   **Explicit two-backend routing and native solve fixes:**
    *   Hard-remove `"native_fracture"` across all 5 files (`crates/engine/src/cmd/forms.rs`, `crates/engine/src/cmd/solve.rs`, `crates/warp3d/src/lib.rs`, `crates/warp3d/src/native_runner.rs`, `crates/warp3d/tests/native_fracture.rs`).
    *   Under `backend: "native"`, attach `fracture_engine` only when `crack_front` is provided or `auto_crack_front: true` is passed (`solve.static`, `solve.nonlinear`, and optional `auto_crack_front: bool` on `solve.run` defaulting to `false`); omitted `auto_crack_front` in `cmd/deck.rs` defaults to `false` under `backend: "native"` and `true` under `backend: "warp3d"`.
    *   Update `crates/engine/src/cmd/forms.rs` (`CRACK_FRONT_FIELD`, `AUTO_CRACK_FRONT`), expose a shared `fieldcraft_engine::native_fracture_eligible(&Session, Option<&str>) -> bool` helper (single source of truth for thermal/`Tet10` eligibility across `native_fracture.rs` and `ui-egui`), and update `crates/ui-egui/src/{lib.rs, context.rs}` so `crack_front` is preserved when toggling between `"warp3d"` and `"native"`, the session-only notice shows for both backends, and `open_form` pre-fills `auto_crack_front: true` under `"native"` only when `crack_front` exists and `native_fracture_eligible` is `true`.
    *   For linear `Procedure::Static {}` with fracture requested, run `solve_static` once and wrap `StaticResult::displacement` + `Model` in a lazy read-only `GaussPointSnapshot` adapter (`StaticSnapshot` in `crates/engine/src/native_fracture.rs`) that uses the already-`pub` `fieldcraft_fem::{elasticity, SolidElement}` (`Formulation::from_section`, `linear_snapshot`, `nodal_initial_to_points`) and evaluates element strains/stresses on-demand only over `PreparedDomain::halo_elements()`. Gate `InitialStateJ7J8` (`inc = 0` with `u = 0` and $\sigma^0$ via `nodal_initial_to_points` → `inc = 1` with `StaticResult::displacement`) strictly on `model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. })) && fieldcraft_model::initial::left_out(model, step).is_none()`, and fail fast pre-solve on `InitialField::Temperature`, `Load::Temperature`, or `BoundaryCondition::Temperature`.
    *   Add `solve_nonlinear_chain_with` in `crates/solver/src/nonlinear.rs` (1-line wrapper around `chain_results(..., true, options)`), return `static_result: StaticResult` + `ancestor_results: Vec<StaticResult>` on `NativeFractureSolution` so native nonlinear fracture stores all newly solved `continues_from` ancestors in `Session` and initializes `s.results_view` when empty, set `step1_is_elastic: None` on chained steps, and fail fast if `imperfection` is active anywhere in the resolved `continues_from` ancestor chain.
*   **Default-on `warp3d` feature gate and plugin-ready UI boundary:**
    *   Gate `crates/warp3d` behind a default-on `warp3d` Cargo feature on `fieldcraft-engine`, gating `cmd/warp3d.rs`, WARP3D check-preview re-exports (`CheckScope`, `Warp3dCheckReport`, `Warp3dDiagnostic`, `warp3d_check_preview`), WARP3D branches in `cmd/{deck,results,solve,file}.rs`, and WARP3D tests in `cmd/deck/read_tests.rs`, `units.rs`, and `tests/crack_ffs_e2e.rs`, while keeping `crates/warp3d/src/runner.rs` gated on `#[cfg(not(target_arch = "wasm32"))]`.
    *   Provide lightweight `#[cfg(not(feature = "warp3d"))]` stubs in `crates/engine` only for the active `ui-egui` status/note surface (`Warp3dBinarySource`, `Warp3dBinaryStatus`, `Warp3dQuickNote`, `warp3d_binary_status`, `effective_structural_backend`, `warp3d_quick_note`) so `crates/ui-egui` builds both with and without `warp3d` without scattering `#[cfg]` directives across UI files.
    *   Keep `crates/ui-egui/src/ffs_panel.rs` strictly isolated as a vertical slice (host surface limited to `open_ffs`, `open_fad`, `sync_ffs_panel_visibility`, `ffs_body`, `fad_body`, and `overlay`, with zero external UI modules reading `FfsState` internals), and consolidate the panel's `fieldcraft_engine::ffs` pre-query helpers (`material_defaults`, `reaction_bc_sets`, `elastic_reference_steps`) into a single read-only `fieldcraft_engine::ffs::context(&Session, &str) -> FfsPanelContext` helper (leaving `crates/ui-egui/src/results_panel.rs` untouched in PR 9).
*   **Verification gates green:**
    *   Pass `cargo xtask layers`, `cargo xtask libm`, `cargo xtask unit-factors`, `cargo check -p fieldcraft-engine --no-default-features`, `cargo test -p fieldcraft-engine --no-default-features --lib`, `cargo test -p fieldcraft-engine --no-default-features --test crack_ffs_e2e`, `cargo check -p fracture_engine`, `cargo check -p ffs_part9 --target wasm32-unknown-unknown`, `cargo check -p fieldcraft-engine --target wasm32-unknown-unknown`, and crate test suites for `ffs_part9`, `fracture_engine`, `fieldcraft-warp3d`, and `fieldcraft-engine`, plus regenerated `docs/features.md`.

## Architecture & Data Contracts

### 1. `crates/ffs_part9` Module Layout

```text
crates/ffs_part9/src/
├── lib.rs            // public facade: evaluate(&FfsAssessmentInput) -> Result<FfsReport, FfsError>
├── input.rs          // DrivingForceSeries, MaterialInput, ElasticPairing, FfsAssessmentInput
├── profile.rs        // ring exclusion, spread status, StationProfile, StepStationPoint
├── fad/
│   ├── mod.rs        // FadConfig, FadSummary, FadPoint, reserve_factor()
│   └── curves.rs     // Option 1, Option 2 (Annex 2E / RO / Bilinear / Table), Option 3 (libm)
├── toughness.rs      // ToughnessInput (KMat, JIc; future: Annex 9F CVN, Master Curve T_0)
└── report.rs         // FfsReport, FfsDiagnostic, DiagnosticSeverity
```

Future Part 9 annexes (`fad/constraint.rs` for §9G.5, `fad/secondary.rs` for Annex 9E/9H $\Phi$, `tearing.rs` for $J\text{-}R$, `ref_stress.rs` for Annex 9C, `fatigue.rs` for §9.4.3) are pure functions over `&DrivingForceSeries` + their own optional config block.

### 2. Core Solver-Neutral Types (`crates/ffs_part9/src/input.rs` & `report.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KinematicsMode {
    SmallStrain,
    FiniteStrain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StressState {
    PlaneStrain,
    PlaneStress,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverity {
    Warning,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RingSample {
    pub ring: usize,
    pub j: f64,
    pub k_i: Option<f64>,
    pub k_ii: Option<f64>,
    pub k_iii: Option<f64>,
    pub t_11: Option<f64>,
    pub t_33: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StationSample {
    pub domain_id: String,
    pub front_nodes: Vec<u32>,
    pub focus_node: Option<u32>,
    pub s_norm: f64,
    pub s_length: Option<f64>,
    pub rings: Vec<RingSample>,
    pub interaction_stress_state: Option<StressState>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IncrementSample {
    /// Solver-neutral step/increment number; serialized as `warp_step` for results.ffs parity.
    #[serde(rename = "warp_step")]
    pub increment: usize,
    pub frame_index: Option<usize>,
    /// Matched converged solver increment ordinal (stored separately on FadPoint).
    pub converged_increment: usize,
    pub load_factor: f64,
    pub stations: Vec<StationSample>,
    /// Pre-summed scalar reaction at this increment (populated for LrInput::ReactionRatio).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reaction_scalar: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DrivingForceSeries {
    pub step_name: String,
    pub is_nonlinear: bool,
    pub kinematics: KinematicsMode,
    pub increments: Vec<IncrementSample>,
    pub active_frame: Option<usize>,
    pub domains_truncated: bool,
    pub step1_is_elastic: Option<bool>,
    pub planned_steps: Option<usize>,
    pub completed_steps: Option<usize>,
    pub reaction_truncated: bool,
    pub reaction_bc_has_mpc: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum StressStrainCurve {
    Bilinear { young: f64, yield_stress: f64, tangent_modulus: f64 },
    /// Monotonic `(plastic_strain, true_stress)` pairs in SI.
    Table { young: f64, points: Vec<(f64, f64)> },
    RambergOsgood { young: f64, sigma_ys: f64, alpha: f64, n: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaterialInput {
    pub young: Option<f64>,
    pub poisson: Option<f64>,
    pub sigma_ys: Option<f64>,
    pub sigma_uts: Option<f64>,
    pub has_plasticity: bool,
    pub model_curve: Option<StressStrainCurve>,
    pub material_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElasticPairing {
    pub series: DrivingForceSeries,
    pub load_scale: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FfsAssessmentInput {
    pub series: DrivingForceSeries,
    pub material: MaterialInput,
    pub ring_exclusion: RingExclusion,
    pub domain_id: Option<String>,
    pub fad: Option<FadConfig>,
    pub elastic_pairing: Option<ElasticPairing>,
    // Future additive Option<...> blocks (omitted in PR 9):
    // flaw_geometry (Annex 9C), secondary_stress (Annex 9E/9H),
    // constraint (§9G.5), tearing (J-R), fatigue (§9.4.3).
}
```

Wire-compatibility notes for `ffs_part9` output types (`FfsReport`, `StationProfile`, `StepStationPoint`, `EvaluatedStep`, `FadPoint`, `FadSummary`):
*   `FadPoint` keeps **both** `#[serde(rename = "warp_step")] pub step_number: usize` and `pub increment: usize` (preserving the distinct JSON keys already consumed by `results.ffs` and CSV exports), plus `k_r_elastic: Option<f64>`, `k_r_epfm: Option<f64>`, and `f_opt3: Option<f64>`.
*   `FadSummary` adds `#[serde(default)] pub toughness_is_estimated: bool` (`false` for `KMat` and `JIc` in PR 9).
*   `ToughnessInput`, `LrInput`, and `FadOption` carry `#[non_exhaustive]` for future Part 9 variants; internal workspace matches keep exhaustive arms inside `ffs_part9` and an explicit unsupported fallback at Layer 6.

### 3. Layer 6 Adapter (`crates/engine/src/ffs.rs`)

`crates/engine/src/ffs.rs` owns four FieldCraft-specific translations (~300–400 LOC) plus `FfsPanelContext`:
1.  **Step/frame alignment:** Maps `StaticResult::nonlinear` converged frames (skipping non-converged/cutback records, without discarding valid unloading or constant-load hold increments; Option 3 curve monotonicity is validated inside `ffs_part9`) and `FractureData.step_numbers` into `Vec<IncrementSample>`.
2.  **Material extraction:** Reads the crack-zone solid material from `Model` into `MaterialInput` (converting `Plastic::Bilinear` / `Plastic::Table` into `StressStrainCurve`).
3.  **Reaction extraction:** Sums `StaticResult` nodal reactions on `bc_set` per matched increment into `IncrementSample::reaction_scalar` and populates `reaction_truncated` / `reaction_bc_has_mpc`.
4.  **Option 3 pairing & UI context:** Resolves `elastic_step`, validates load scale (`verify_elastic_step_load_scale`), builds `Option<ElasticPairing>`, and provides `pub fn context(session: &Session, step: &str) -> FfsPanelContext { defaults, bc_sets, elastic_steps }` so `ffs_panel.rs` performs one read-only context call per evaluation pass.

### 4. Pure Layer 2 Fracture Contracts (`crates/fracture_engine`) & Native Runner (`crates/engine/src/native_fracture.rs`)

*   `crates/fracture_engine/src/contract.rs`: Owns `CrackFrontSpec`, `DomainIntegralResult`, `RingIntegral`, `InteractionStressState`, `CrackFunctionType`, and `MAX_RINGS_PER_DOMAIN = 64` (shared with `crates/warp3d` when enabled). `DiagnosticSeverity` lives solely in `crates/ffs_part9` and is re-exported by `crates/warp3d::check` (`fieldcraft-warp3d` depends on `ffs_part9`, `Class::Standalone`).
*   `crates/fracture_engine/src/front_order.rs`: Owns `OrderedFront`, `order_crack_front(..., allow_wedge6: bool)` (with the ~25-line `touching_axial_edges` / `touches_cap_edge` helper guarded by `allow_wedge6`), and `resolve_crack_normal_and_symmetry`. `crates/fracture_engine/Cargo.toml` adds no `fieldcraft-solver` dependency or `native-runner` feature.
*   `crates/engine/src/native_fracture.rs` (moving `native_runner.rs` out of `crates/warp3d` into Layer 6 `crates/engine`, which already depends on `fieldcraft-fem`):
    *   Owns `NativeFractureSolution` (`pub static_result: StaticResult`, `pub ancestor_results: Vec<StaticResult>`, `fracture`, `step_numbers`, `domains_truncated`, `step1_is_elastic`, `warnings`), `native_fracture_eligible(&Session, Option<&str>) -> bool`, `run_native_fracture` (supporting `continues_from` chains via `fieldcraft_solver::solve_nonlinear_chain_with`, setting `step1_is_elastic: None` on chained steps, and failing fast if `imperfection` is active anywhere in the resolved `continues_from` ancestor chain), and the absorbed `detect_crack_face_loads` bore-wall alignment fix.
    *   **Lazy `StaticSnapshot` for `Procedure::Static {}`:** Runs `solve_static` once without cloning `Model`, validates thermal absence via `step_has_thermal` beforehand, and wraps `StaticResult` + `Model` in a lazy `GaussPointSnapshot` over `PreparedDomain::halo_elements()` using the already-`pub` `fieldcraft_fem::{elasticity, SolidElement}` (`Formulation::from_section`, `SolidElement::linear_snapshot`, `nodal_initial_to_points`). When `model.initial_fields().values().any(|f| matches!(f, InitialField::Stress { .. })) && fieldcraft_model::initial::left_out(model, step).is_none()`, interpolates nodal $\sigma^0$ via `nodal_initial_to_points` and feeds `inc = 0` (`u = 0`, $\sigma^0$) to `capture_baseline` / `InitialStateJ7J8`, followed by `inc = 1` (`StaticResult::displacement`) for J/interaction evaluation.

### 5. `warp3d` Feature Gate & `engine` Stubs

*   `crates/engine/Cargo.toml`: `fieldcraft-warp3d = { workspace = true, optional = true }`, `fracture_engine = { workspace = true }`, `ffs_part9 = { workspace = true }`, `[features] default = ["warp3d"], warp3d = ["dep:fieldcraft-warp3d"]`.
*   When `not(feature = "warp3d")`: `crates/engine` omits `cmd/warp3d.rs` (`warp3d.check` command), gates `CheckScope` / `Warp3dCheckReport` / `Warp3dDiagnostic` / `warp3d_check_preview` plus `deck.read`/`deck.write`/`results.read` `"warp3d"` paths, rejects `backend: "warp3d"` / `format: "warp3d"` with a clear feature-disabled `EngineError::Params`, and exposes stub types/functions (`Warp3dBinarySource`, `Warp3dBinaryStatus`, `Warp3dQuickNote`, `warp3d_binary_status`, `effective_structural_backend`, `warp3d_quick_note`) so `crates/ui-egui` compiles with zero UI `#[cfg]` clutter.

## Non-Goals

*   **Milestones 2, 3A, 3B, and 4:** ASME B36.10M presets, `Session::crack_metadata`, body-tagged idempotent `mesh.crack`, targeted Annex 9C $\sigma_{\text{ref}}$ helpers, `relax.rs` protected node-set guard, headless `a/t` sweeps, lifting the whole-model `Tet10` bans for the 3A `Hex20`-in-`Tet10` `Tie` spike, curved conformal `Orange` transition shells, and `Local CAD` B-rep workflows are out of scope for PR 9 and deferred to separate design documents.
*   **Layer 0 / Layer 4 / Layer 5 schema changes:** No edits to `crates/model`, `crates/doc`, or `crates/io` file formats or schemas.
*   **Premature plugin crates:** No new `fracture-contract` or `crack-mesh` crate before upstream defines a `Plugin` trait; `crates/mesh/src/crack/` stays inside `crates/mesh`.
*   **Implementing post-FAD Part 9 methods in PR 9:** Only the data-model extension slots (`Option<...>` blocks, `#[non_exhaustive]` enums, per-ring `t_11`/`t_33`, `toughness_is_estimated`) land in PR 9; §9G.5 constraint FAD, Annex 9E/9H $\Phi$, $J\text{-}R$ tearing, CTOD, and fatigue growth are deferred to follow-up PRs.
*   **Legacy backend alias:** No deprecated compatibility alias for `"native_fracture"`.
*   **Native thermal fracture:** Native thermal fracture (`InitialField::Temperature`, `Load::Temperature`, `BoundaryCondition::Temperature`) is out of scope; `backend: "warp3d"` handles thermal fracture in the meantime.
*   **Bulk Annex 9C $\sigma_{\text{ref}}$ tables & `results_panel.rs` refactoring:** Deferred to follow-up PRs (`results_panel.rs::summarize_fracture_spread` stays untouched in PR 9).
*   **Uncommitted V&V 10 workspace changes:** Existing uncommitted changes under `crates/warp3d/tests/vv10/` and `docs/designs/warp3d-vv10-verification-validation.md` (if any) are left untouched by this design.

## Resolved Design Calls

1.  **Pending `ffs.rs` / `cmd/ffs.rs` / `native_runner.rs` diff:** Absorbed directly into PR 9 (`crates/ffs_part9`, `crates/engine/src/cmd/ffs.rs`, `crates/engine/src/native_fracture.rs`), dropping the `min_after` monotonic filter and dead `!inc.converged` check from `ffs.rs` so unloading/hold increments stay intact, and leaving any V&V 10 files untouched.
2.  **Runner placement (`crates/engine/src/native_fracture.rs`) & `DiagnosticSeverity`:** `native_runner.rs` + `StaticSnapshot` live in `crates/engine` rather than `crates/fracture_engine` so `crates/fracture_engine` stays 100% solver-free (zero `native-runner` feature, 1:1 syncable with `WARP3D-RUST`, `EGM.md` accurate). `DiagnosticSeverity` is defined solely in `crates/ffs_part9` and re-exported by `crates/warp3d::check` (`fieldcraft-warp3d` depends on `ffs_part9`), avoiding any enum mismatch across `engine` and `warp3d`.
3.  **`ffs_panel.rs` & Solve form UX:** `ffs_panel.rs` uses a single read-only `fieldcraft_engine::ffs::context(&Session, &str) -> FfsPanelContext` (`results_panel.rs` untouched). In desktop Solve forms, `ui-egui` preserves `crack_front` when toggling between `"warp3d"` and `"native"`, shows the session-only notice for both, and pre-fills `auto_crack_front: true` under `"native"` only when `crack_front` exists and `fieldcraft_engine::native_fracture_eligible(&session, step)` returns `true`; omitted `auto_crack_front` in `cmd/deck.rs` defaults to `false` under `"native"` and `true` under `"warp3d"`.
4.  **`solve.run`, `continues_from`, & `StaticSnapshot`:** `solve.run` accepts optional `auto_crack_front: bool` (default `false`) and forwards it to `solve.static` / `solve.nonlinear`. `NativeFractureSolution` keeps `static_result` + `ancestor_results: Vec<StaticResult>` so `Session` stores all newly solved `continues_from` ancestors, sets `step1_is_elastic: None` on chained steps, and fails fast if `imperfection` is active anywhere in the resolved `continues_from` ancestor chain. `StaticSnapshot` uses the already-`pub` `fieldcraft_fem::{elasticity, SolidElement}` (`Formulation::from_section`, `linear_snapshot`, `nodal_initial_to_points`) over `PreparedDomain::halo_elements()`, triggers `InitialStateJ7J8` only when `InitialField::Stress` exists and `left_out(model, step).is_none()`, and fails fast on thermal loads/BCs/`InitialField::Temperature`.
5.  **Narrow `warp3d` feature stubs:** `crates/engine` stubs only the `ui-egui` status/note surface when `not(feature = "warp3d")`, and gates `CheckScope`, `Warp3dCheckReport`, `Warp3dDiagnostic`, `warp3d_check_preview`, `deck.read`/`deck.write`/`results.read` WARP3D paths, and WARP3D tests (`read_tests.rs`, `units.rs`, `crack_ffs_e2e.rs`) behind `#[cfg(feature = "warp3d")]`.

## Critical User Journeys (CUJs)

### CUJ 1: Native Elastic or EPFM Fracture Solve and Part 9 Assessment Without WARP3D

*   **Given:** A `fieldcraft-engine` build compiled with `--no-default-features` (or default features with no WARP3D binary installed), and a 3D `Hex8`/`Hex20` cracked model with a `crack_front` node set and a `Static` or `NonlinearStatic` step (no thermal fields/loads/BCs).
*   **When:** The analyst runs `solve.static` or `solve.nonlinear` with `backend: "native"` and either an explicit `crack_front` object or `auto_crack_front: true` (or uses the desktop `Solve` dialog with its pre-filled `auto_crack_front: true` toggle), followed by `results.ffs` (or opens the FFS / FAD panels).
*   **Then:** `fracture_engine` computes domain integrals (`J`, `K_I`, `K_II`, `K_III`, `T_11`, `T_33`) using the native solver (via the lazy `StaticSnapshot` adapter for linear static steps, including `InitialField::Stress` if active, and honoring `continues_from` chaining via `solve_nonlinear_chain_with` for nonlinear steps), initializes `results_view` if empty, stores `FractureData`, and `results.ffs` evaluates the Part 9 FAD through `ffs_part9` with backend-neutral diagnostics/UI copy and full `results.ffs` / CSV parity.

### CUJ 2: Standard Native Structural Solve Without Fracture Overhead

*   **Given:** A 3D structural model (including models that happen to contain a node set named `crack_front`, or arbitrary `Tet10`/mixed meshes) and a `Static` or `NonlinearStatic` step.
*   **When:** A CLI script or API caller invokes `solve.static`, `solve.nonlinear`, or `solve.run` with `backend: "native"` (or default backend) without passing `crack_front` or `auto_crack_front: true`.
*   **Then:** FieldCraft runs plain `solve_static` or `solve_nonlinear_chain` without invoking `fracture_engine`, incurring zero fracture-evaluation overhead and zero crack-front validation errors.

### CUJ 3: Thermal Fracture Guardrail Under `backend: "native"`

*   **Given:** A cracked model containing `InitialField::Temperature`, `Load::Temperature`, or `BoundaryCondition::Temperature` and a `Static` or `NonlinearStatic` step.
*   **When:** The analyst invokes `solve.static` or `solve.nonlinear` with `backend: "native"` and `crack_front` or `auto_crack_front: true`.
*   **Then:** The command fails fast before solving with a clear error explaining that native fracture does not yet support thermal fields/loads, pointing to `backend: "warp3d"` when the `warp3d` feature is compiled in.

### CUJ 4: Standalone `ffs_part9` Assessment on Native Rust and `wasm32`

*   **Given:** A caller (FieldCraft engine on native/WASM, or an external Rust consumer) with a `DrivingForceSeries` and `FfsAssessmentInput` in SI units, including Option 1/2/3 parameters and pre-extracted `StressStrainCurve` inputs (with optional extension blocks reserved for Annex 9F CVN/Master Curve, Annex 9E/9H residual stress, §9G.5 constraint, and $J\text{-}R$ tearing).
*   **When:** The caller compiles `ffs_part9` for native or `wasm32-unknown-unknown` and runs Part 9 evaluation.
*   **Then:** `ffs_part9` compiles with zero workspace dependencies, produces bit-identical deterministic `FfsReport` values via `libm`, surfaces `toughness_is_estimated` on `FadSummary` (`false` for `KMat`/`JIc`), and passes `cargo xtask layers`, `cargo xtask libm`, and `cargo xtask unit-factors`.

## Alternatives Considered

### Alternative A: Five-Crate Split (`fracture-contract`, `crack-mesh`, etc.) Upfront
*   **Pros:** Mirrors a future runtime plugin SDK layout immediately.
*   **Cons:** Adds `xtask/src/layers.rs` boilerplate and duplicates validation helpers before upstream defines a `Plugin` trait, while `crates/ui-egui` already has zero dependency on `crates/warp3d`.
*   **Reason for Rejection:** Extracting only `crates/ffs_part9` (`Class::Standalone`) and consolidating native fracture into existing `crates/fracture_engine` delivers full decoupling with minimal crate churn.

### Alternative B: Put `native_runner.rs` Inside `crates/fracture_engine` Behind a `native-runner` Feature
*   **Pros:** Groups `run_native_fracture` next to `PreparedDomain` in Layer 2.
*   **Cons:** Adds `fieldcraft-solver` as a normal dependency and a `native-runner` Cargo feature to `crates/fracture_engine`, blurring its `EGM.md` boundary as a stateless post-processor and creating `#[cfg]` divergence from `ExMonsterJoker/WARP3D-RUST`.
*   **Reason for Rejection:** `crates/engine` already depends on both `fieldcraft-solver` and `fracture_engine`, and is the sole production caller of `run_native_fracture`; keeping `native_runner.rs` + `StaticSnapshot` in `crates/engine/src/native_fracture.rs` keeps `crates/fracture_engine` 100% solver-free.

### Alternative C: Propagate `#[cfg(feature = "warp3d")]` Across `crates/ui-egui` or Add a New `results.ffs.context` Command
*   **Pros:** Eliminates engine stubs or avoids any Rust helper call in `ffs_panel.rs`.
*   **Cons:** Scatters conditional compilation across UI panels and adds premature command/schema surface (`docs/features.md`) before a `Plugin` trait exists.
*   **Reason for Rejection:** Lightweight `#[cfg(not(feature = "warp3d"))]` stubs in `crates/engine` plus `fieldcraft_engine::ffs::context` keep `ui-egui` clean and changes reversible.

### Alternative D: Keep Cloning `Model` into `solve_nonlinear_with` for Linear `Static` Fracture
*   **Pros:** Reuses `SolverSnapshot` verbatim without writing a linear adapter.
*   **Cons:** Clones the entire `Model` and routes linear static solves through the Newton solver.
*   **Reason for Rejection:** Wrapping `StaticResult` + `Model` in `StaticSnapshot` over `PreparedDomain::halo_elements()` using `SolidElement::linear_snapshot` avoids cloning `Model` and matches `solve_static` exactness (including `InitialField::Stress`).

### Alternative E: Keep Deprecated `"native_fracture"` Alias or Lift `Tet10` Bans in PR 9
*   **Pros:** Preserves an unreleased string or prepares Milestone 3A early.
*   **Cons:** `"native_fracture"` only exists in 5 files on an unreleased branch; lifting `Tet10` bans without the 3A `Tie` benchmark gate expands PR 9 risk.
*   **Reason for Rejection:** Hard-removing `"native_fracture"` avoids dead code, and lifting `Tet10` bans stays scoped to Milestone 3A.

## Non-Functional Requirements

*   **Safety & No-Crash Invariants:** All touched crates (`ffs_part9`, `fracture_engine`, `fieldcraft-warp3d`, `fieldcraft-engine`, `fieldcraft-ui-egui`) keep `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]`. Hostile inputs (`NaN`, `Inf`, empty rings, out-of-range increments, unknown `domain_id`, `n == 0`) return typed errors (`FfsError`, `FractureError`, `EngineError`).
*   **Determinism & Unit Hygiene:** `ffs_part9` uses `BTreeMap`/`BTreeSet` and `libm::{pow, exp, log}` exclusively, passing `cargo xtask libm` (registered in `CPU_CRATES`) and `cargo xtask unit-factors`. All internal values are SI.
*   **Platform & Feature Portability:** `ffs_part9`, `fracture_engine`, and `fieldcraft-engine` compile for `wasm32-unknown-unknown` (`crates/warp3d/src/runner.rs` remains `#[cfg(not(target_arch = "wasm32"))]`); `fracture_engine` builds without `fieldcraft-solver` in normal dependencies; `fieldcraft-engine --no-default-features` builds and passes unit tests without `fieldcraft-warp3d`.
*   **Backward Compatibility:** `results.ffs` JSON payloads and `results.export.csv` (`ffs` and `fracture`) preserve existing keys and column header prefixes; new fields (`toughness_is_estimated`, `k_r_elastic`, `k_r_epfm`, `f_opt3`) are strictly additive/optional.

## Risks & Mitigations

*   **`FadPoint` `warp_step` vs. `increment` serde collision:** Renaming `warp_step` to `increment` on `FadPoint` would collide with `FadPoint::increment`. *Mitigation:* Name the field `step_number` (`#[serde(rename = "warp_step")]`) on `FadPoint` and verify round-trip JSON parity against pre-PR-9 fixtures.
*   **`StaticSnapshot` element formulation / `InitialField::Stress` drift from `solve_static`:** Linear `StaticSnapshot` could diverge from `solve_static` if section integration (`Full` vs. `Reduced` / `IncompatibleModes` / `Hybrid`) or nodal initial-stress interpolation differs. *Mitigation:* Reuse `fieldcraft_fem::elasticity`, `Formulation::from_section`, `fieldcraft_fem::SolidElement::linear_snapshot`, and `nodal_initial_to_points` matching `crates/solver/src/system.rs`, trigger `InitialStateJ7J8` only when `InitialField::Stress` exists and `left_out(model, step).is_none()`, and back with a regression test comparing `StaticSnapshot` J/K and `InitialStateJ7J8` against `solve_nonlinear_with`.
*   **`warp3d` feature-gate breakage in tests or downstream targets (`cli`, `mcp`, `apps/fieldcraft`):** Integration tests or `ui-egui` helpers might assume `warp3d` is always enabled. *Mitigation:* Gate WARP3D tests in `crates/engine/tests/crack_ffs_e2e.rs`, `crates/engine/src/cmd/deck/read_tests.rs`, and `crates/engine/src/units.rs` with `#[cfg(feature = "warp3d")]`, gate `warp3d_check_preview` exports alongside `cmd/warp3d.rs`, keep `ui-egui` status/note stubs clean, and run `--no-default-features` checks in CI.
*   **`WARP3D-RUST` sync drift in `crates/fracture_engine`:** Putting solver dependencies into `crates/fracture_engine` would break standalone syncing. *Mitigation:* Keep `native_fracture.rs` in `crates/engine`, leaving `crates/fracture_engine` purely dependent on `fem` and `model`.

## Detailed Implementation Plan

All changes stay inside `Cargo.toml`, `xtask/`, `crates/ffs_part9/`, `crates/fracture_engine/`, `crates/solver/`, `crates/warp3d/`, `crates/engine/`, `crates/ui-egui/`, and `docs/features.md`. No changes touch `crates/model`, `crates/doc`, `crates/io`, or `tests/vv10/`.

### Stage 1: Standalone `crates/ffs_part9` (`ffs_part9`)
1.  **Workspace & `xtask` registration:**
    *   Add `ffs_part9 = { path = "crates/ffs_part9" }` and `fracture_engine = { path = "crates/fracture_engine" }` to `[workspace.dependencies]` in `Cargo.toml`.
    *   Register `("ffs_part9", Class::Standalone)` in `xtask/src/layers.rs` `TABLE`, and add `"ffs_part9"` to `CPU_CRATES` in `xtask/src/libm_calls.rs`.
2.  **Create `crates/ffs_part9`:**
    *   `Cargo.toml`: `serde`, `serde_json`, `libm` (`workspace = true`, zero workspace crate dependencies).
    *   `src/{lib.rs, input.rs, profile.rs, toughness.rs, report.rs, fad/mod.rs, fad/curves.rs}`: migrate pure SI FAD/profile/spread/Option 1-2-3 math from `crates/warp3d/src/ffs.rs` (replacing `f64::{powf, exp, ln}` with `libm::{pow, exp, log}`, absorbing the pending `k_r_elastic`, `k_r_epfm`, `f_opt3` edits, adding `toughness_is_estimated: bool`, `#[non_exhaustive]` on `ToughnessInput`/`LrInput`/`FadOption`, and `Option<...>` extension hooks, while defining `DiagnosticSeverity` here only and omitting `RingSample::ctod`).
    *   Port unit tests + API TR 579-A Benchmark 1 curve tests from `crates/warp3d/src/ffs.rs` into `crates/ffs_part9` tests.

### Stage 2: Consolidate Fracture Contracts in `crates/fracture_engine` & Native Runner in `crates/engine`
1.  **`crates/fracture_engine` (`src/{lib.rs, contract.rs, front_order.rs}`):**
    *   Keep `crates/fracture_engine/Cargo.toml` unchanged (`fieldcraft-solver` stays in `[dev-dependencies]` only, no `native-runner` feature).
    *   Add `src/contract.rs` (`CrackFrontSpec`, `DomainIntegralResult`, `RingIntegral`, `InteractionStressState`, `CrackFunctionType`, `MAX_RINGS_PER_DOMAIN = 64`).
    *   Add `src/front_order.rs`: move `order_crack_front(..., allow_wedge6: bool)` + `OrderedFront` + `resolve_crack_normal_and_symmetry` + the ~25-line `wedge6` edge check (`touching_axial_edges`, `touches_cap_edge`) from `crates/warp3d/src/{fracture.rs, wedge6.rs}`.
2.  **`crates/solver/src/nonlinear.rs`:**
    *   Expose `pub fn solve_nonlinear_chain_with(model: &Model, step: Option<&str>, limits: &Limits, predecessor: Option<&StaticResult>, options: NonlinearOptions<'_>) -> Result<Vec<StaticResult>>` delegating to `chain_results(..., true, options)`.
3.  **`crates/engine/src/native_fracture.rs`:**
    *   Move `native_runner.rs` (with the absorbed bore-wall `detect_crack_face_loads` fix and unit test) from `crates/warp3d`, replacing `Warp3dSolution` / `Warp3dError` with `NativeFractureSolution` (`static_result`, `ancestor_results: Vec<StaticResult>`, `fracture`, `step_numbers`, `domains_truncated`, `step1_is_elastic`, `warnings`) / `EngineError` and removing `"native_fracture"` references. Move non-WARP3D native fracture tests into `crates/engine/tests/`.
    *   Replace `Model` cloning on `Procedure::Static {}` with `solve_static` + lazy `StaticSnapshot` over `PreparedDomain::halo_elements()` (using the already-`pub` `fieldcraft_fem::{elasticity, SolidElement}`: `Formulation::from_section`, `linear_snapshot`, and `nodal_initial_to_points` when `InitialField::Stress` exists and `left_out(model, step).is_none()` for `inc = 0` → `inc = 1` `InitialStateJ7J8`), failing fast pre-solve on thermal fields/loads/BCs.
    *   Update `NonlinearStatic` path to accept optional predecessor `StaticResult`, run `solve_nonlinear_chain_with`, store target + newly solved `ancestor_results`, set `step1_is_elastic: None` when `continues_from` is active, and fail fast if `imperfection` is active anywhere in the resolved `continues_from` ancestor chain.
4.  **`crates/warp3d` cleanup:**
    *   Add `ffs_part9 = { workspace = true }` to `crates/warp3d/Cargo.toml` and re-export `ffs_part9::DiagnosticSeverity` from `crates/warp3d/src/check.rs` (deleting the duplicate enum).
    *   Delete `crates/warp3d/src/{ffs.rs, native_runner.rs}` and `crates/warp3d/tests/native_fracture.rs`.
    *   Re-export neutral DTOs from `crates/warp3d/src/lib.rs`, delegate `crates/warp3d/src/fracture.rs::order_crack_front` to `fracture_engine::front_order(..., true)`, and gate `runner.rs` subprocess/IO parts cleanly on `#[cfg(not(target_arch = "wasm32"))]`.

### Stage 3: `crates/engine` & `crates/ui-egui` Decoupling and Feature Gate
1.  **`crates/engine/Cargo.toml` & `src/lib.rs`:**
    *   Add `ffs_part9`, `fracture_engine`, and optional `fieldcraft-warp3d` behind default-on `warp3d` feature.
    *   Rename `Warp3dFractureData` → `FractureData`, switch `Session::fracture_results` to `&[fracture_engine::DomainIntegralResult]`, re-export `ffs_part9::DiagnosticSeverity`, `native_fracture_eligible`, and `fracture_engine` types, and gate `CheckScope`, `Warp3dCheckReport`, `Warp3dDiagnostic`, and `warp3d_check_preview` behind `#[cfg(feature = "warp3d")]`.
2.  **`crates/engine/src/ffs.rs` & `src/cmd/ffs.rs`:**
    *   Build `crates/engine/src/ffs.rs` as the L6 adapter (~300–400 LOC) translating `Model` + `StaticResult` + `FractureData` into `ffs_part9::FfsAssessmentInput` (filtering non-converged/cutback records without dropping unloading/hold increments) and exposing `FfsPanelContext` (`context(&Session, &str)`).
    *   Update `crates/engine/src/cmd/ffs.rs` (keeping the absorbed `k_r_elastic`, `k_r_epfm`, `f_opt3` CSV columns) and replace `"WARP3D fracture results"` strings with backend-neutral wording.
3.  **`crates/engine/src/cmd/{solve,deck,forms}.rs`:**
    *   Hard-remove `StructuralBackend::NativeFracture` / `"native_fracture"` from `forms.rs` (`SOLVER_BACKEND`), `solve.rs`, and `CommandSpec::params`; drop `"(WARP3D backend only)"` from `CRACK_FRONT_FIELD` and update `AUTO_CRACK_FRONT` help/hint text.
    *   Switch `cmd/deck.rs` (`parse_crack_front`, `resolve_auto_crack_front`) to `fracture_engine::*`, defaulting omitted `auto_crack_front` to `false` under `backend: "native"` and `true` under `backend: "warp3d"`.
    *   Under `backend: "native"`, invoke `crate::native_fracture::run_native_fracture` **only** when `crack_front` is explicitly passed or `auto_crack_front: true` is passed; support optional `auto_crack_front: bool` (default `false`) on `solve.run`; store `ancestor_results` + `static_result` and initialize `s.results_view` when empty after native fracture solves.
    *   Fail fast before solving when native fracture is requested with thermal fields/loads/BCs or active `imperfection` anywhere in the `continues_from` chain, pointing to `backend: "warp3d"` when `#[cfg(feature = "warp3d")]` is enabled.
4.  **WARP3D feature gates & stubs (`crates/engine`):**
    *   Gate `cmd/warp3d.rs`, WARP3D paths in `cmd/{deck,results,solve}.rs`, `cmd/deck/read_tests.rs` (7 WARP3D tests), `units.rs` WARP3D parity test, and WARP3D tests in `tests/crack_ffs_e2e.rs` with `#[cfg(feature = "warp3d")]`.
    *   Provide `#[cfg(not(feature = "warp3d"))]` stubs in `crates/engine/src/cmd/mod.rs` (or `warp3d_stub.rs`) only for `Warp3dBinarySource`, `Warp3dBinaryStatus`, `Warp3dQuickNote`, `warp3d_binary_status`, `effective_structural_backend`, `warp3d_quick_note`.
    *   Switch `crates/engine/src/results.rs` re-exports (`DomainIntegralResult`, `RingIntegral`) to `fracture_engine` and neutralize `"WARP3D fracture results"` messages in `cmd/{file,results}.rs`.
5.  **`crates/ui-egui` & `docs/features.md`:**
    *   Update `crates/ui-egui/src/ffs_panel.rs` to call `fieldcraft_engine::ffs::context(&app.session, &plot.view.step)` once per `prepare_and_evaluate` pass, and neutralize `"WARP3D crack-front fracture results"` in `check_fracture_ready` (`ffs_panel.rs:741`) and `files.rs:2241`.
    *   Update `crates/ui-egui/src/{lib.rs, context.rs}` so toggling `backend` between `"warp3d"` and `"native"` preserves `crack_front`, the session-only crack-front notice shows for both, and `open_form` pre-fills `auto_crack_front: true` under `"native"` when `crack_front` exists and `fieldcraft_engine::native_fracture_eligible(&self.session, step)` returns `true`.
    *   Regenerate `docs/features.md` (`cargo run -p fieldcraft-cli -- features > docs/features.md`).

### Stage 4: Polish, Verification & Commit Hygiene
1.  Run `/simplify`, `cargo fmt --all`, `cargo clippy` across all touched crates, and fold fixups cleanly per `AGENTS.md` (`git rebase -i --autosquash`).

## Verification Plan

Run these gates after implementation (using configured Cargo target slots per repo hygiene rules):

*   **Architecture, Determinism & Unit Hygiene:**
    *   `cargo xtask layers`
    *   `cargo xtask libm`
    *   `cargo xtask unit-factors`
*   **Feature Matrix & WASM Targets:**
    *   `cargo check -p fracture_engine`
    *   `cargo check -p fieldcraft-engine --no-default-features`
    *   `cargo test -p fieldcraft-engine --no-default-features --lib`
    *   `cargo test -p fieldcraft-engine --no-default-features --test crack_ffs_e2e --message-format=short`
    *   `cargo check -p ffs_part9 --target wasm32-unknown-unknown`
    *   `cargo check -p fieldcraft-engine --target wasm32-unknown-unknown`
    *   `cargo check -p fieldcraft-ui-egui --no-default-features` *(if `ui-egui` exposes pass-through feature, else default `cargo check -p fieldcraft-ui-egui`)*
*   **Crate Test Suites:**
    *   `cargo test -p ffs_part9 --message-format=short`
    *   `cargo test -p fracture_engine --message-format=short`
    *   `cargo test -p fieldcraft-warp3d --message-format=short`
    *   `cargo test -p fieldcraft-engine --lib --message-format=short`
    *   `cargo test -p fieldcraft-engine --test crack_ffs_e2e --message-format=short`
    *   `cargo test -p fieldcraft-ui-egui ffs_panel --message-format=short`
*   **Formatting, Clippy & Generated Docs:**
    *   `cargo fmt --all -- --check`
    *   `cargo clippy -p ffs_part9 -p fracture_engine -p fieldcraft-warp3d -p fieldcraft-engine -p fieldcraft-ui-egui --all-targets -- -D warnings`
    *   Verify `docs/features.md` matches `cargo run -p fieldcraft-cli -- features`.
