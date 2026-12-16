# API 579-1 (2021) Part 9 Wave B — PR B1: Thermal/Heat BCs, Transient Shock Bridge & Per-Frame FFS Evaluation

*   **Author:** Aris Akbar Prabowo (@ExMonsterJoker)
*   **Status:** Proposed
*   **Date:** 2026-12-16
*   **Parent Plan:** [api579_part9_completion_and_vv10_plan.md](./api579_part9_completion_and_vv10_plan.md)
*   **Baseline:** `warp3d/develop @ 73a17760`

---

## Overview

PR B1 is the first of three sequential pull requests in Wave B of the API 579-1 / ASME FFS-1 (2021) Part 9 completion plan. It extends `fieldcraft-WARP3D` from isothermal mechanical fracture mechanics to steady coupled thermo-mechanical fracture, transient thermal-shock fracture sweeps, and per-frame, per-station Fitness-For-Service (FFS) toughness and yield evaluation for 3D `Hex20` models.

The target user is a structural integrity or FFS engineer running 3D `Hex20` fracture models via CLI, JSON scripts, or `ui-egui` who needs steady and transient thermal stress intensity factors ($K_I$) and $J$-integrals without manually copying nodal temperature fields between thermal and structural solves.

PR B1 maintains existing crate boundaries:
1. `solve_static_batch_rhs()` in `crates/solver` reuses existing `Reduction::rhs()` and `Reduction::expand()` over one sparse Cholesky factorization for multi-frame thermal load sweeps `f_i` (PR B2 can reuse `Reduction::set_values()` when prescribed displacements vary).
2. `StepFractureHistory` (in `crates/engine` / `crates/io`) wraps `crates/fracture_engine::DomainIntegralResult` without modifying `crates/fracture_engine` (preserving 1:1 sync with `WARP3D-RUST`, the upstream Rust fracture-mechanics kernel) and persists in an optional `fracture.json` entry under conditional `FORMAT_VERSION` `6 -> 7` (keeping `FORMAT_VERSION = 6` when `fracture.json` is absent).

---

## The Problem

At baseline `73a17760`, four concrete gaps block coupled thermal and transient thermal-shock FFS workflows:

1. **Blocked thermal procedures and divergent `InitialField::Temperature` semantics:** `crates/engine/src/native_fracture.rs::classify_native_fracture_step()` rejects `Procedure::CoupledTemperatureDisplacement`, `step_has_non_structural_thermal()`, and `InitialField::Temperature` in `NonlinearStatic`, even though the underlying solver routines already support heat conduction. Additionally, `static_on()` (`crates/solver/src/analysis.rs`) uses `InitialField::Temperature` (`T_0`) to override `mat.thermal.reference_temperature` per node as the zero-strain baseline, whereas `crates/solver/src/nonlinear.rs` ignores `InitialField::Temperature` and always measures thermal strain from `reference_temperature`.
2. **No transient thermal-shock bridge within 16 GB RAM and format-6 ZIP rules:** `crate::heat::temperatures_at()` discards intermediate transient frames from `HeatResult`. Holding `HeatResult.frames`, sparse stiffness `k`, Cholesky factor `chol: Factor`, and full per-frame `StaticResult` (`ElementStress` with 27 Gauss points × 6 components per `Hex20` element) in memory simultaneously can exceed 16 GB RAM on large 3D fracture meshes with many transient frames. Persisting per-frame crack-front results cannot alter `fracture_engine::DomainIntegralResult` and cannot drop an unlisted JSON sidecar into a `.fieldcraft` archive because `crates/io/src/lib.rs::read_versioned()` rejects any unlisted ZIP or manifest entry.
3. **Single-increment hardcoding and missing `sigma_ys(T)` in `crates/ffs_part9`:** Both `crates/ffs_part9/src/lib.rs` (`evaluate_with_profiles()`) and `crates/ffs_part9/src/mat.rs` (`evaluate_mat()`) short-circuit `!input.series.is_nonlinear` to `increments.first()` at `load_factor = 1.0`, dropping frames `2..N` in multi-frame linear `Static` thermal-shock sweeps. Additionally, `mat.rs` lacks a `sigma_ys(T)` curve evaluator (`evaluate_mat()` uses scalar `sigma_ys`), and `ToughnessInput` requires a non-optional `assessment_temp_k: f64`.
4. **Silent numerical fallbacks and missing refusal guards:** `static_on()` maps missing nodal temperatures via `unwrap_or(0.0)` (0.0 K / -273.15 °C), `ffs_part9/src/profile.rs` only warns on multiple crack-zone materials instead of refusing bimaterial interfaces, temperature-dependent $E(T)$ or $\nu(T)$ has no batch/crack-zone guard, and `reference_temperature` and interior crack-face thermal defaults are not explicitly validated or logged.

---

## Goals

*   **Unblock thermal fracture procedures and unify `T_0` semantics:** Permit `Procedure::CoupledTemperatureDisplacement` in `run_static_fracture()`, and unblock `step_has_non_structural_thermal()` and `InitialField::Temperature` for small-strain `NonlinearStatic` in `classify_native_fracture_step()`. Unify `nonlinear.rs` with `static_on()` so `InitialField::Temperature` (`T_0`) overrides `mat.thermal.reference_temperature` per node (falling back to `reference_temperature` with diagnostics when absent), verified by comparing linear `Static` against elastic `NonlinearStatic` for `T_0 != T_ref`.
*   **Introduce single-factorization `solve_static_batch_rhs()`:** Add `solve_static_batch_rhs()` in `crates/solver` reusing `Reduction::rhs()` and `Reduction::expand()` over one `chol: Factor` for constant-stiffness, identical-DOF-mask batches of nodal load vectors `f_i`.
*   **Deliver explicit transient thermal-shock chaining:** Require an explicit cached `HeatResult` in `Session` (the in-memory engine workspace state holding model, results, and hashes; populated via `solve.heat`, with no hidden auto-solve), validating `fieldcraft_io::results::definition_hash()` freshness and finite temperature coverage for all structural solid elements. Support linear `Static` sweeps via `solve_static_batch_rhs()`, and support `NonlinearStatic` transients via `ThermalFieldFrames<'a>` (with engine-side frame selection/decimation), allowing pure-thermal steps without `continues_from` or constant mechanical preload via `continues_from`, rejecting new mechanical loads on the transient step, pinning nonlinear increments to target frame boundaries $t_k$, and interpolating `time_s` on Newton cutbacks.
*   **Stream per-frame extraction within the 16 GB RAM budget:** Stream domain integrals per frame and retain full 3D `StaticResult` fields only for the peak driving-force frame ($\arg\max_k \max_s J(s, t_k)$ over finite $J$, breaking ties by earliest `k`, or final frame when no crack front is active). Fail fast if any `front_nodes` entry lacks a finite temperature in `HeatResult`.
*   **Persist lightweight histories without breaking format-6 or `fracture_engine`:** Record `temperature_k` and `time_s` in a FieldCraft-owned `StepFractureHistory` wrapper in `crates/engine` / `crates/io` (leaving `fracture_engine::DomainIntegralResult` untouched), persisted in an optional manifest-hashed `fracture.json` entry (capped at `64 MiB`) under conditional `FORMAT_VERSION` `6 -> 7` (writing `FORMAT_VERSION = 6` when `fracture.json` is absent and keeping `results.bin` untouched).
*   **Support multi-frame `temp_source` evaluation in `crates/ffs_part9` (`wasm32`-clean):** Keep `crates/ffs_part9` zero-workspace-dependency and `wasm32`-clean. Fix multi-frame linear `Static` frame handling in `evaluate_with_profiles()` and `evaluate_mat()`. Add `temp_source: "scalar" | "station_field"`, honor explicit `fad/assessment_temp` (a `FadConfig` / CLI key path) in `"scalar"` mode with `ffs.transient_temp_overridden_by_scalar`, reject `"station_field"` paired with `fad/assessment_temp` or `ToughnessInput::assessment_temp_k` as a conflict error, change `ToughnessInput::assessment_temp_k` to `Option<f64>`, and emit `ffs.station_temp_ignored_for_constant_toughness` when `"station_field"` is paired with temperature-invariant `KMat`/`JIc`.
*   **Add `sigma_ys(T)`, `Annex9I` temperature envelope, and provenance:** Add `eval_sigma_ys_curve()` with `sigma_ys_curve` input, clamp cold-shock flow stress via $\sigma_{\text{flow}} = \max(\sigma_{ys}(T), (\sigma_{ys}(T) + \sigma_{uts}) / 2)$ so $L_{r,\max} \ge 1.0$ (`ffs.sigma_ys_exceeds_uts`, or `ffs.transient_constant_sigma_ys` when scalar), evaluate `Annex9I` (`StationSelection::Annex9I` front-integrated toughness/FAD mode) + `station_field` at $\min_s T(s, t_k)$ for $K_{\text{mat}}(T)$ and $\max_s T(s, t_k)$ for $\sigma_{ys}(T)$ with `ffs.annex9i_station_temp_envelope`, record per-point `assessment_temp_k`, `k_mat`, and `sigma_ys` on `FadPoint`, and emit a temporary PR B1 `results.ffs` warning whenever thermal loads are active without `SecondaryOverride` (`FadConfig.secondary_override` manual primary/secondary split override).
*   **Enforce refusal and diagnostic guards:** Refuse bimaterial crack-zone interfaces (elements inside the domain-integral $q$-function support) in `prepare_domain()` / `classify_native_fracture_step()`, refuse temperature-dependent $E(T)$ or $\nu(T)$ in batch static sweeps and spatially varying $E(T)$ across crack-zone elements, refuse missing nodal temperatures in `static_on()`, log and validate `reference_temperature`, and default interior crack faces (element faces on the crack-plane boundary) to adiabatic with an opt-in convection flag and warning for ID-cracked (inner-diameter surface-breaking) walls.

---

## Non-Goals

*   **PR B2 scope:** Dual-RHS `F_P` / `F_SR` primary/secondary splitting, `StationProfile.split` wiring, API 579-1 Sec. 9.4.3.2 elastic follow-up recategorization, and Lei (2005) sequential EPFM $J$ for Level 3 Method C.
*   **PR B3 scope:** API 579-1 Annex 9D weld residual stress kernel, `model.initial_field.weld_residual`, procedure-split Step-0 equilibrium, and the full PR B3 ASME V&V 10-2019 Roache GCI and experimental benchmark suite (PTSE-1/2, NESC-1, Bouchard / NeT TG1 & TG4).
*   **Bimaterial or spatially varying $E(T)$ domain integrals:** Explicitly refused in Wave B until $I_{\text{mat}}$ (the material-inhomogeneity domain-integral correction term) is implemented.
*   **Upstream `fracture_engine` or `crates/model` API 579-1 coupling:** `DomainIntegralResult` and `crates/model` primitives stay free of API 579-1 semantics.
*   **Hidden auto-solve of `HeatTransfer`:** Transient structural fracture requires an explicit cached `HeatResult` from `Session`.
*   **Waves C–D and formal verification toolchains:** Auto limit-load, Annex 9G.4, 1D COA / LBB, multi-flaw interaction, subcritical crack growth, and Lean 4 / `Aeneas`.

---

## Open Questions

None for PR B1.

---

## Critical User Journeys (CUJs)

### CUJ 1: Steady Coupled Thermo-Mechanical Fracture with Unified `InitialField::Temperature`

*   **Given**: A 3D `Hex20` cracked model with `InitialField::Temperature` (`T_0 != reference_temperature`), heat-transfer BCs (`BoundaryCondition::Temperature`, `Convection`, `SurfaceFlux`, `Radiation`, or `HeatSource`), adiabatic interior crack faces, and a single homogeneous isotropic material (linear-elastic for `CoupledTemperatureDisplacement`, or elastic-plastic for small-strain `NonlinearStatic`).
*   **When**: The engineer runs a fracture solve under `Procedure::CoupledTemperatureDisplacement` or small-strain `Procedure::NonlinearStatic`.
*   **Then**: The solver measures thermal strain from `T_0` identically in both `Static` and `NonlinearStatic`, logs `reference_temperature` and adiabatic crack-face assumptions, refuses any missing nodal temperature instead of falling back to `0.0 K`, extracts $K_I$ and $J$, and records `temperature_k` in `StepFractureHistory`.

### CUJ 2: Linear `Static` Transient Thermal-Shock Sweep with Streaming Peak-Frame Retention

*   **Given**: A `Session` holding a fresh cached `HeatResult` (populated by `solve.heat`, matching `definition_hash()` and covering all structural solid nodes) for a transient `HeatTransfer` step on a 3D `Hex20` mesh with temperature-independent $(E, \nu)$.
*   **When**: The engineer runs a linear `Static` fracture sweep across selected `HeatResult` frames `t_1 .. t_N`.
*   **Then**: `solve_static_batch_rhs()` solves all $N$ thermal load vectors against a single sparse Cholesky factorization, streams domain integrals per frame, retains full 3D `StaticResult` fields only for the peak driving-force frame ($\arg\max_k \max_s J(s, t_k)$), writes lightweight `StepFractureHistory` into format-7 `fracture.json`, and preserves format-6 output when `fracture.json` is absent.

### CUJ 3: `NonlinearStatic` Pressurized Thermal Shock and Per-Frame `results.ffs` Assessment

*   **Given**: A `NonlinearStatic` step (either pure-thermal without `continues_from` or with constant mechanical preload carried via `continues_from`) followed by a transient `ThermalFieldFrames` chilling step, plus temperature-dependent $K_{\text{mat}}(T)$ and $\sigma_{ys}(T)$ curves configured with `temp_source: "station_field"`.
*   **When**: The engineer runs `results.ffs` after the transient fracture solve.
*   **Then**: `solve_nonlinear_chain_with()` pins increments to target frame boundaries $t_k$ (interpolating `time_s` across Newton cutbacks); `crates/ffs_part9` evaluates every frame and crack-front station at its local $T(s, t_k)$ (clamping $\sigma_{\text{flow}} = \max(\sigma_{ys}(T), (\sigma_{ys}(T) + \sigma_{uts}) / 2)$ with `ffs.sigma_ys_exceeds_uts` if cold-shock $\sigma_{ys}(T) > \sigma_{uts}$), records per-point `assessment_temp_k`, `k_mat`, and `sigma_ys` on `FadPoint`, and emits the temporary PR B1 thermal-split warning when `SecondaryOverride` is absent.

---

## Technical Plan (Architecture)

PR B1 connects thermal/heat boundary conditions, cached transient `HeatResult` fields, single-factorization multi-RHS static solves, streaming crack-front domain integral extraction, conditional format-7 `.fieldcraft` persistence, and per-frame/per-station API 579-1 Part 9 evaluation without breaking crate layering (`crates/model` stays free of API 579-1 rules; `crates/fracture_engine` stays 1:1 synced with `WARP3D-RUST`; `crates/ffs_part9` stays zero-workspace-dependency and `wasm32`-clean).

```text
Session (cached HeatResult from solve.heat)
  |-- [definition_hash() + solid-node coverage + (E, nu) check]
  v
crates/engine/src/native_fracture.rs
  |-- Static / CoupledTempDisp ---------> crates/solver/src/analysis.rs::solve_static_batch_rhs()
  |                                         (1 Cholesky factor, Reduction::rhs/expand, N x f_i -> stream)
  |-- NonlinearStatic (ThermalFieldFrames<'a>)
  |     + optional continues_from ------> crates/solver/src/nonlinear.rs::solve_nonlinear_chain_with()
  |                                         (pin increments to t_k, cutback time_s interp -> emit at t_k)
  v
Per-frame callback -> crates/fracture_engine (untouched DomainIntegralResult)
  |-- stream ElementStress-free extraction; retain full 3D StaticResult only for argmax_k max_s J(s, t_k)
  v
StepFractureHistory (crates/engine, crates/io)
  |-- fracture.json (optional; FORMAT_VERSION = 7 if present, 6 if absent; results.bin untouched)
  v
crates/engine/src/ffs.rs -> crates/ffs_part9 (wasm32-clean, zero workspace deps)
  |-- per-frame, per-station K_mat(T) & sigma_ys(T) -> FfsReport (FadPoint + diagnostics)
```

### 1. Procedure Unblocking, `T_0` Unification & Refusal Guards

*   **Procedure routing (`crates/engine`):** Route `Procedure::CoupledTemperatureDisplacement` into `run_static_fracture()`. Permit `step_has_non_structural_thermal()` and `InitialField::Temperature` for small-strain `NonlinearStatic` (`nonlinear_geometry: false`, isotropic thermal expansion), while keeping `FiniteStrain` + active thermal loads, orthotropic thermal expansion + active thermal loads, and `Plastic::JohnsonCook` blocked.
*   **Unified `InitialField::Temperature` (`T_0`) contract (`crates/solver`):** Standardize `nonlinear.rs` on `static_on()`'s contract (`system.rs::thermal_strain()`): nodal `InitialField::Temperature` (`T_0`) overrides `mat.thermal.reference_temperature` per node as the zero-strain baseline, falling back to `reference_temperature` with a logged diagnostic when `T_0` is absent. Replace silent `0.0 K` missing-node temperature fallbacks in `static_on()` with an explicit error naming the step and missing node IDs. Validate and log `reference_temperature` (display units and K) at solve start.
*   **Crack-face & material guards (`crates/engine`):** Default interior crack faces to adiabatic with an opt-in `crack_face_convection` flag. Emit a warning when `crack_face_convection == false`, the crack front is surface-breaking (an open front whose endpoint nodes lie on the exterior solid-mesh boundary), and any thermal BC (`Convection`, `SurfaceFlux`, `Radiation`, or `Temperature`) on the `CoupledTemperatureDisplacement` step or linked `HeatTransfer` step touches at least one surface-breaking crack-front endpoint node (or any exterior face of a crack-front element). Refuse bimaterial crack-zone interfaces in `prepare_domain()` / `classify_native_fracture_step()` (naming offending materials/sections), and refuse spatially varying $E(T)$ across active crack-zone elements until $I_{\text{mat}}$ is implemented.

### 2. Single-Factorization Batch Solver (`solve_static_batch_rhs`)

*   **Reuse `Reduction` (`crates/solver`):** Add `solve_static_batch_rhs()` reusing existing `Reduction::rhs()` and `Reduction::expand()` (no duplicate `constraints.rs` methods). Factor `kff` once into `chol: Factor`, back-substitute each nodal load vector `f_i`, and invoke a streaming callback `(frame_index, u_i)` without building `N` full `StaticResult` payloads.
*   **Constant-stiffness invariant:** Restrict `solve_static_batch_rhs()` to temperature-independent $(E, \nu)$ across all structural elements and identical Dirichlet DOF masks; refuse batch thermal sweeps if any structural material defines temperature-dependent $E(T)$ or $\nu(T)$.

### 3. Transient Thermal-Shock Bridge & Streaming Peak-Frame Retention

*   **Explicit cached `HeatResult` contract (`crates/engine`):** For `Static` / `NonlinearStatic` thermal-shock steps, require a cached `HeatResult` in `Session` (populated by `solve.heat`), selecting `heat_step` explicitly (or the model's single `HeatTransfer` step when omitted; refusing ambiguity if multiple heat steps exist). Validate freshness via `fieldcraft_io::results::definition_hash()` against `Session::result_inputs` and verify finite temperature coverage for all structural solid element nodes and `front_nodes`. For `CoupledTemperatureDisplacement`, pull `StepFractureHistory.temperature_k` directly from the coupled `StaticResult` temperature field (`frame_index: 0`, `time_s: None`, failing fast if any `front_nodes` entry is missing or non-finite), never auto-bind to a cached `HeatResult`, and reject `heat_step` / `heat_frames` with `Error::Params`.
*   **Linear `Static` transient sweep:** Select/decimate frames in `crates/engine` (`heat_frames`), build one nodal thermal load vector `f_i` per selected frame $t_k$, and stream through `solve_static_batch_rhs()`.
*   **`NonlinearStatic` transient bridge (`crates/solver`):** Pass a borrowed `ThermalFieldFrames<'a>` view (pre-filtered by `crates/engine`) into `solve_nonlinear_chain_with()`. Allow pure-thermal `NonlinearStatic` steps without `continues_from` or constant mechanical preload via `continues_from`; reject new mechanical loads on the transient step. Reconcile $T(t_0)$ against $T_{\text{prev}}$ (from `prev_temps` if `Some`, or the unified `T_0` / `T_ref` baseline if `None`), refusing mismatches exceeding `1e-3 K`. Pin nonlinear solver increments to land on every target frame boundary $t_k$ (interpolating nodal temperatures in `time_s` on Newton cutbacks, refusing non-monotonic or out-of-range `time_s`), and emit fracture snapshots at each $t_k$.
*   **Streaming extraction:** Compute `DomainIntegralResult` per frame from `(u_i, T_i)` without constructing full-mesh `ElementStress`, nodal stress extrapolation, or reaction tables for intermediate frames. Run full `StaticResult` post-processing only once on the peak driving-force frame ($\arg\max_k \max_s J(s, t_k)$).

### 4. `StepFractureHistory` & Conditional Format-7 `fracture.json`

*   **1:1 `WARP3D-RUST` sync boundary:** Keep `crates/fracture_engine::DomainIntegralResult` unchanged. Wrap per-frame domain integral outputs in `StepFractureHistory` (`frames: Vec<FrameFractureRecord>` -> `stations: Vec<StationFractureRecord>` keyed by `(frame_index, domain_id)` with `temperature_k` and `time_s`).
*   **Conditional `.fieldcraft` archive format (`crates/io`):** Keep `results.bin` untouched and mark solver scratch fields `#[serde(skip)]`. Write `fracture.json` as an optional manifest-hashed ZIP entry capped at `64 MiB` (`Error::Limit` on overflow), bumping `FORMAT_VERSION` conditionally from `6` to `7` (with `v6_to_v7` in `crates/io/src/migrate.rs`) only when `fracture.json` is present (`FORMAT_VERSION = 6` otherwise). Update `read_versioned()` to accept optional `fracture.json` for `FORMAT_VERSION >= 7` while preserving strict rejection of unlisted parts.

### 5. Per-Frame, Per-Station `crates/ffs_part9` Evaluation

*   **Multi-frame linear `Static` fix:** Remove the `!input.series.is_nonlinear` single-increment short-circuit in both `evaluate_with_profiles()` and `evaluate_mat()` so multi-frame linear `Static` thermal-shock series evaluate all frames `1..N`.
*   **Temperature source & toughness curves:** Change `ToughnessInput::assessment_temp_k` to `Option<f64>`. Add `temp_source: TempSource` (`"scalar" | "station_field"`, defaulting to `"scalar"` for Wave A compatibility; a single tagged enum `Scalar(f64) | StationField` is noted as a future cleanup if Wave A JSON compatibility is relaxed). Honor `fad/assessment_temp` in `"scalar"` mode (emitting `ffs.transient_temp_overridden_by_scalar` when station temperatures vary), reject `"station_field"` paired with either `fad/assessment_temp` or `ToughnessInput::assessment_temp_k: Some(_)` as a conflict error, and emit `ffs.station_temp_ignored_for_constant_toughness` when `"station_field"` is paired with temperature-invariant `KMat`/`JIc`.
*   **`Annex9I` & $\sigma_{ys}(T)$ cold-shock clamp:** Add `eval_sigma_ys_curve()` using `sigma_ys_curve` on `MaterialInput` / `FadConfig`. When cold-shock temperatures push $\sigma_{ys}(T) > \sigma_{uts}$, clamp $\sigma_{\text{flow}} = \max(\sigma_{ys}(T), (\sigma_{ys}(T) + \sigma_{uts}) / 2)$ so $L_{r,\max} \ge 1.0$ and emit `ffs.sigma_ys_exceeds_uts` (or `ffs.transient_constant_sigma_ys` when `sigma_ys` is scalar). When `Annex9I` front integration is paired with `"station_field"`, evaluate $K_{\text{mat}}(T)$ at $\min_s T(s, t_k)$ and $\sigma_{ys}(T)$ at $\max_s T(s, t_k)$, emitting `ffs.annex9i_station_temp_envelope`. Record per-point `assessment_temp_k`, `k_mat`, and `sigma_ys` on `FadPoint`, and emit the temporary PR B1 `results.ffs` warning whenever thermal loads are active without `SecondaryOverride`.

---

## Alternatives Considered

### Alternative A: Unversioned JSON Sidecar or Format-5 Fallback
*   **Pros:** Avoids `FORMAT_VERSION` bump (`6 -> 7`).
*   **Cons:** `read_versioned()` strictly whitelists optional parts per version and rejects unlisted entries; falling back to format `5` downgrades existing format-6 archives and breaks `crates/io/src/migrate.rs`.
*   **Reason for Rejection:** Conditional `FORMAT_VERSION` `6 -> 7` (with `v6_to_v7`) preserves format-6 saves for non-fracture models while keeping `read_versioned()` strict.

### Alternative B: Adding `temperature_k` and `time_s` Directly to `fracture_engine::DomainIntegralResult`
*   **Pros:** Fewer wrapper types in `crates/engine` and `crates/io`.
*   **Cons:** Breaks 1:1 upstream sync with `WARP3D-RUST` and leaks FieldCraft / API 579-1 semantics into `crates/fracture_engine`.
*   **Reason for Rejection:** FieldCraft-owned `StepFractureHistory` keeps `crates/fracture_engine` 1:1 synced.

### Alternative C: Duplicate `Reduction::*_with_prescribed` or Hardcoded 2-RHS Solver
*   **Pros:** Isolates batch RHS code from `Reduction` state.
*   **Cons:** Duplicates `Reduction::rhs()`, `expand()`, and `set_values()`, risking bypassed `constant_motion` and `dropped` tie-consistency checks.
*   **Reason for Rejection:** Reusing existing `Reduction` methods in `solve_static_batch_rhs()` avoids duplication and preserves tie-consistency validation.

### Alternative D: Retaining Full `StaticResult` for Every Frame or Peak-$K_r$ Frame Instead of Peak-$J$
*   **Pros:** Instant 3D stress contour inspection on every frame or directly on the minimum-margin FFS frame.
*   **Cons:** Retaining all `ElementStress` payloads risks >16 GB OOM on large meshes; selecting by peak $K_r$ couples `native_fracture` (`crates/engine`) to `ffs_part9` toughness curves during solve time.
*   **Reason for Rejection:** Streaming extraction (`max J`) avoids OOM and keeps `native_fracture` decoupled from `ffs_part9` (lazy on-demand reconstruction from `(u_k, T_k)` can be added later).

### Alternative E: Out-of-Core `HeatResult` Paging vs. In-Memory `HeatResult` + Streaming `ElementStress`
*   **Pros:** Reduces `HeatResult` RAM on extreme multi-thousand-frame runs.
*   **Cons:** `HeatResult` stores 1 scalar per node (`8 B * N_nodes * N_frames`), roughly two orders of magnitude smaller than `ElementStress` (`27 * 6 * 8 = 1296 B * N_elem * N_frames`). Out-of-core paging adds complex disk I/O for minimal gain in PR B1.
*   **Reason for Rejection:** Streaming `ElementStress` while keeping `HeatResult` in memory solves the dominant bottleneck cleanly.

### Alternative F: Allowing Simultaneous Mechanical Ramp During `NonlinearStatic` Thermal Shock
*   **Pros:** Single-step mechanical + thermal ramp.
*   **Cons:** Creates ambiguous coupled load paths in pressurized thermal shock where preload must stay constant while thermal shock evolves.
*   **Reason for Rejection:** Allowing pure-thermal steps or constant mechanical preload via `continues_from` (while rejecting new mechanical loads on the transient step) keeps load paths unambiguous.

---

## Non-Functional Requirements

*   **Memory & Performance (16 GB RAM Ceiling):** Streaming extraction must avoid retaining `N` copies of `ElementStress` (27 Gauss points × 6 components per `Hex20` element) and avoid `N` full-mesh stress extrapolations. Target scale: a 200k-element `Hex20` mesh across 50 transient frames (~13 GB/frame-set if `ElementStress` were retained) stays well under 16 GB when streaming holds 1 `StaticResult`, ~80 MB `HeatResult`, and `chol: Factor`.
*   **Backward Compatibility & Format Safety:** Archives without `fracture.json` continue writing `FORMAT_VERSION = 6`. Archives with `fracture.json` write `FORMAT_VERSION = 7` with a manifest hash and a `64 MiB` size cap (`Error::Limit` on overflow). `crates/fracture_engine::DomainIntegralResult` remains unchanged.
*   **Quantitative Verification Targets:** Linear `Static` vs. elastic `NonlinearStatic` (`T_0 != T_ref`) $J$ and $K_I$ must agree within $10^{-6}$ relative error; thermoelastic $J$ vs. $J(K)$ parity and ring-spread checks must pass within existing `crates/fracture_engine` tolerances.
*   **`wasm32` & Layering Compatibility:** `crates/ffs_part9` must remain zero-workspace-dependency and `wasm32-unknown-unknown` clean. All crates below `apps` must preserve `wasm32` compatibility and `cargo xtask layers` boundaries (`crates/model` stays free of API 579-1 rules).
*   **Safety & Determinism:** Non-test crates forbid `unwrap()`, `expect()`, `panic!`, `unreachable!`, `todo!`, `unimplemented!`, and `unsafe`. All external/input numbers (temperatures, curves, frame indices) must be checked with `.get()` and `is_finite()`, with deterministic `BTreeMap`/sorted iteration order.

---

## Risks & Limits

*   **Memory scaling of `HeatResult` + `chol: Factor`:** Even with `ElementStress` streamed, large meshes with hundreds of un-decimated `HeatResult` frames still hold `N_frames * N_nodes * 8 B` plus `chol: Factor` in RAM. *Mitigation:* Engine-side `heat_frames` decimation (`stride` / `indices`) and omitting `keep_all_frames: true` in PR B1.
*   **`fracture.json` size cap:** Multi-station, multi-frame `StepFractureHistory` JSON is capped at `MAX_FRACTURE_PART_BYTES = 64 << 20` (64 MiB). *Mitigation:* Exceeding 64 MiB aborts archive save with `Error::Limit` (no silent truncation); users decimate via `heat_frames`.
*   **Peak driving-force frame vs. minimum-margin FFS frame:** Full 3D `StaticResult` is retained for $\arg\max_k \max_s J(s, t_k)$ (computed over finite $J$ values; non-finite $J$ is refused; exact ties select the earliest frame index `k`; inactive crack fronts fall back to the final frame). In cold-shock transients where $K_{\text{mat}}(T)$ drops sharply, the minimum-margin FFS frame can occur at a colder frame than `max J`. *Mitigation:* Documented in `results.ffs` output; lazy on-demand `StaticResult` reconstruction from `(u_k, T_k)` is deferred cleanly without coupling `native_fracture` to `ffs_part9`.
*   **Constitutive & thermal model limits:** Bimaterial crack-zone interfaces, temperature-dependent $(E(T), \nu(T))$ in batch static sweeps, spatially varying $E(T)$ in crack-zone elements, finite-strain thermal steps, and orthotropic thermal expansion are explicitly refused until $I_{\text{mat}}$ and full coupled tangents are implemented.

---

## Detailed Implementation Plan

### Target Files to Modify

Implementation is partitioned into four incremental phases with `cargo check` / `cargo test` gates after each phase. `crates/solver/src/constraints.rs` is **not** modified; existing `Reduction::rhs()` and `Reduction::expand()` are reused directly.

---

### Phase 1: Solver (`crates/solver`)

#### 1. `crates/solver/src/analysis.rs` (Modify)
*   In `static_on()`, replace the `unwrap_or(0.0)` fallback for missing nodal temperatures with an `Error::Invalid` naming the step and missing node IDs.
*   Validate `mat.thermal.reference_temperature` (`!is_finite() || <= 0.0` -> `Error::Invalid`) and log it in display units and Kelvin at solve start.
*   Add `solve_static_batch_rhs`:
    ```rust
    pub fn solve_static_batch_rhs<F>(
        model: &Model,
        step: Option<&str>,
        limits: &Limits,
        rhs_loads: &[&[f64]],
        on_frame: F,
    ) -> Result<()>
    where
        F: FnMut(usize, &[f64]) -> Result<()>;
    ```
    *   Refuses temperature-dependent $E(T)$ or $\nu(T)$ on any structural material in the step (`Error::Invalid`), assembles and factors `kff` once into `chol: Factor`, reduces each `f_i` via `red.rhs(f_i, &k)`, back-substitutes, expands via `red.expand(&q, true)`, and invokes `on_frame(i, &u_i)` without allocating `N` `StaticResult` payloads.

#### 2. `crates/solver/src/nonlinear.rs` (Modify)
*   Unify `InitialField::Temperature` (`T_0`) semantics in `Problem::temperature()` and initial-state temperature setup to match `static_on()` / `system.rs::thermal_strain()`: `T_0` overrides `mat.thermal.reference_temperature` per node as the zero-strain baseline, falling back to `reference_temperature` with a logged diagnostic when `T_0` is absent.
*   Add borrowed `ThermalFieldFrames<'a>` and extend `NonlinearOptions<'a>`:
    ```rust
    pub struct ThermalFieldFrames<'a> {
        pub times_s: &'a [f64],
        /// Row-major nodal temperatures (K): `frames.len() == times_s.len()`, each `&[f64]` length `n_nodes`.
        pub nodal_temps_k: &'a [&'a [f64]],
    }

    pub struct NonlinearOptions<'a> {
        // existing fields...
        pub thermal_frames: Option<ThermalFieldFrames<'a>>,
        pub on_target_frame: Option<&'a mut dyn FnMut(usize, f64, &[f64], &[f64]) -> Result<()>>,
    }
    ```
*   In `solve_nonlinear_chain_with()`:
    *   Allow pure-thermal `NonlinearStatic` steps without `continues_from` or constant mechanical preload via `continues_from`; reject *new* mechanical loads on the transient step (`Error::Invalid`).
    *   Reconcile $T(t_0)$ against $T_{\text{prev}}$ (`prev_temps` if `Some`, or the unified `T_0` / `T_ref` baseline if `None`), refusing mismatches > `1e-3 K`.
    *   Validate `times_s` is strictly increasing and finite; pin nonlinear increments to land on every target frame boundary $t_k$, interpolating nodal temperatures linearly in `time_s` during Newton cutbacks and refusing out-of-range `time_s`, and invoke `on_target_frame(k, t_k, &u_k, &t_k_nodal)` at each $t_k$.
*   Add unit test comparing linear `Static` vs. elastic `NonlinearStatic` for `T_0 != T_ref` ($J$/$K_I$ parity within $10^{-6}$), `solve_static_batch_rhs()` equivalence, missing nodal temperature error, and `ThermalFieldFrames` cutback interpolation.

#### 3. `crates/solver/src/lib.rs` (Modify)
*   Re-export `solve_static_batch_rhs` and `ThermalFieldFrames`.

**Phase 1 Checkpoint (WSL `slot-4`):**
*   `cargo check -p fieldcraft-solver --message-format=short`
*   `cargo test -p fieldcraft-solver --lib --message-format=short`

---

### Phase 2: Persistence & Part 9 FFS Kernel (`crates/io`, `crates/ffs_part9`)

#### 4. `crates/io/src/lib.rs`, `crates/io/src/migrate.rs` & `crates/io/src/results.rs` (Modify)
*   Define `StepFractureHistory` in `crates/io/src/results.rs` (re-exported for `crates/engine`):
    ```rust
    pub const FRACTURE_PART: &str = "fracture.json";
    pub const MAX_FRACTURE_PART_BYTES: u64 = 64 << 20;

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct StepFractureHistory {
        pub step: String,
        pub frames: Vec<FrameFractureRecord>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct FrameFractureRecord {
        pub frame_index: usize,
        pub time_s: Option<f64>,
        pub stations: Vec<StationFractureRecord>,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    pub struct StationFractureRecord {
        pub domain_id: String,
        pub temperature_k: Option<f64>,
        pub domain: fieldcraft_fracture_engine::DomainIntegralResult,
    }
    ```
    *   Mark any solver scratch fields `#[serde(skip)]`. `crates/fracture_engine::DomainIntegralResult` is untouched.
*   Bump `FORMAT_VERSION` conditionally `6 -> 7` (`crates/io/src/lib.rs`): write `FORMAT_VERSION = 7` only when `fracture.json` is present (`FORMAT_VERSION = 6` otherwise; `results.bin` untouched). Enforce `MAX_FRACTURE_PART_BYTES` (`Error::Limit` on overflow).
*   Add `v6_to_v7` no-op metadata migration step to `STEPS` in `crates/io/src/migrate.rs`.
*   Update `read_versioned()` in `crates/io/src/lib.rs` to use the direct deserialization fast path for `matches!(format, 6 | FORMAT_VERSION)`, bump the manifest part-count cap from `required.len() + 3 + MAX_MESH_SOURCES` to `required.len() + 4 + MAX_MESH_SOURCES`, and whitelist optional `FRACTURE_PART` only when `format >= 7` (rejecting it on `format < 7` and preserving strict rejection of unlisted parts).

#### 5. `crates/ffs_part9/src/toughness.rs` (Modify)
*   Change `ToughnessInput::assessment_temp_k` from `f64` to `#[serde(default)] pub assessment_temp_k: Option<f64>`.

#### 6. `crates/ffs_part9/src/profile.rs` (Modify)
*   Add `#[serde(default, skip_serializing_if = "Option::is_none")] pub temperature_k: Option<f64>` and `#[serde(default, skip_serializing_if = "Option::is_none")] pub time_s: Option<f64>` to both `StationProfile` and `StepStationPoint`.

#### 7. `crates/ffs_part9/src/input.rs` & `crates/ffs_part9/src/fad/mod.rs` (Modify)
*   Add `TempSource` in `crates/ffs_part9/src/fad/mod.rs` (re-exported in `lib.rs`):
    ```rust
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum TempSource {
        #[default]
        Scalar,
        StationField,
    }
    ```
*   Add `#[serde(default)] pub temp_source: TempSource` and `#[serde(default, skip_serializing_if = "Option::is_none")] pub sigma_ys_curve: Option<Vec<[f64; 2]>>` to `FadConfig` (`fad/mod.rs`), and `#[serde(default, skip_serializing_if = "Option::is_none")] pub sigma_ys_curve: Option<Vec<[f64; 2]>>` to `MaterialInput` (`input.rs`).
*   Add provenance fields solely on `FadPoint` in `crates/ffs_part9/src/fad/mod.rs` (not `report.rs`):
    ```rust
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assessment_temp_k: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k_mat: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_ys: Option<f64>,
    ```

#### 8. `crates/ffs_part9/src/mat.rs` & `crates/ffs_part9/src/lib.rs` (Modify)
*   Remove the `!input.series.is_nonlinear` single-increment short-circuit in both `evaluate_mat()` (`mat.rs`) and `evaluate_with_profiles()` (`lib.rs`) so multi-frame linear `Static` thermal-shock series evaluate all frames `1..N`.
*   Add new `eval_sigma_ys_curve(curve: Option<&[[f64; 2]]>, scalar_ys: Option<f64>, temp_k: f64) -> Result<f64, FfsError>` in `mat.rs` and call it from both `evaluate_mat()` and `evaluate_with_profiles()`.
*   Implement `TempSource` resolution in `lib.rs`:
    *   `TempSource::Scalar`: requires `fad/assessment_temp` or `ToughnessInput::assessment_temp_k` (error if missing); emits `ffs.transient_temp_overridden_by_scalar` when station temperatures vary.
    *   `TempSource::StationField`: requires explicit opt-in; rejects `fad/assessment_temp` or `ToughnessInput::assessment_temp_k: Some(_)` as a conflict error; emits `ffs.station_temp_ignored_for_constant_toughness` when paired with `KMat`/`JIc`.
    *   `StationSelection::Annex9I` + `TempSource::StationField`: evaluates $K_{\text{mat}}(T)$ at $\min_s T(s, t_k)$ and $\sigma_{ys}(T)$ at $\max_s T(s, t_k)$, emitting `ffs.annex9i_station_temp_envelope`.
*   Clamp cold-shock flow stress when $\sigma_{ys}(T) > \sigma_{uts}$: $\sigma_{\text{flow}} = \max(\sigma_{ys}(T), (\sigma_{ys}(T) + \sigma_{uts}) / 2)$ so $L_{r,\max} \ge 1.0$, emitting `ffs.sigma_ys_exceeds_uts` (or `ffs.transient_constant_sigma_ys` when `sigma_ys` is scalar).
*   Populate `assessment_temp_k`, `k_mat`, and `sigma_ys` on every `FadPoint`.

**Phase 2 Checkpoint (WSL `slot-4`):**
*   `cargo check -p fieldcraft-io -p ffs_part9 --message-format=short`
*   `cargo check -p ffs_part9 --target wasm32-unknown-unknown --message-format=short`
*   `cargo test -p fieldcraft-io --lib --message-format=short`
*   `cargo test -p fieldcraft-io --test formats --message-format=short`
*   `cargo test -p ffs_part9 --lib --message-format=short`

---

### Phase 3: Engine Orchestration & Commands (`crates/engine`)

#### 9. `crates/engine/src/native_fracture.rs` (Modify)
*   Keep `run_native_fracture()` with its existing signature as a thin wrapper delegating to `run_native_fracture_with_thermal()` (`heat: None`, `&NativeThermalOptions::default()`):
    ```rust
    pub struct NativeThermalOptions {
        pub heat_step: Option<String>,
        pub frame_stride: Option<usize>,
        pub frame_indices: Option<Vec<usize>>,
        pub crack_face_convection: bool,
    }

    pub fn run_native_fracture_with_thermal(
        model: &Model,
        step: &str,
        crack: Option<&CrackFrontSpec>,
        predecessor: Option<&StaticResult>,
        heat: Option<(&HeatResult, bool /* hash_current */)>,
        thermal_opts: &NativeThermalOptions,
        limits: &Limits,
    ) -> Result<NativeFractureSolution>;
    ```
*   Route `Procedure::CoupledTemperatureDisplacement` into `run_static_fracture()`, extracting `StepFractureHistory.temperature_k` from the coupled `StaticResult` temperature field (`frame_index: 0`, `time_s: None`, failing fast if any `front_nodes` entry is missing or non-finite), without auto-binding to a cached `HeatResult`, and rejecting `heat_step` / `heat_frames` with `Error::Params`.
*   In `classify_native_fracture_step()`, permit `step_has_non_structural_thermal()` and `InitialField::Temperature` for small-strain `NonlinearStatic` (`nonlinear_geometry: false`, isotropic thermal expansion); keep `FiniteStrain` + thermal loads, orthotropic thermal expansion + thermal loads, and `Plastic::JohnsonCook` blocked.
*   Enforce refusal guards: refuse bimaterial crack-zone interfaces in `prepare_domain()` and `classify_native_fracture_step()` (naming offending materials/sections), refuse spatially varying $E(T)$ across active crack-zone elements (non-constant $E(T)$ curve with $> 10^{-6}$ relative temperature spread across crack-zone nodes), and default interior crack faces to adiabatic with opt-in `crack_face_convection` and a topology-based warning when `crack_face_convection == false`, the crack front is surface-breaking (open front with endpoint nodes on the exterior solid-mesh boundary), and any thermal BC (`Convection`, `SurfaceFlux`, `Radiation`, or `Temperature`) on the `CoupledTemperatureDisplacement` step or linked `HeatTransfer` step touches a surface-breaking crack-front endpoint node or an exterior face of a crack-front element.
*   Validate cached `HeatResult` from `Session` (hash freshness checked via `fieldcraft_io::results::definition_hash()` against `Session::result_inputs`, plus finite temperature coverage for all structural solid nodes and `front_nodes`).
*   Select/decimate frames in `crates/engine`, stream domain integral extraction per frame, compute peak driving-force frame $\arg\max_k \max_s J(s, t_k)$ (finite $J$ only; earliest `k` on tie; final frame if no crack front), run full `StaticResult` post-processing only once on that frame, and construct `StepFractureHistory`.

#### 10. `crates/engine/src/cmd/solve.rs` & `crates/engine/src/lib.rs` (Modify)
*   In `cmd/solve.rs`, parse `heat_step?: String`, `heat_frames?: { stride?: usize, indices?: Vec<usize> }`, and `crack_face_convection?: bool` (default `false`) in `solve.static` / `solve.nonlinear`, resolve the cached `HeatResult` and `definition_hash()` freshness from `Session`, and pass them into `run_native_fracture_with_thermal()`.
*   In `crates/engine/src/lib.rs`, store `StepFractureHistory` on `Session` and wire `fracture.json` save/open through `crates/io` (format `7` when present, format `6` otherwise).

#### 11. `crates/engine/src/ffs.rs` & `crates/engine/src/cmd/ffs.rs` (Modify)
*   Map `StepFractureHistory` frames and station `temperature_k` values into `FfsAssessmentInput`.
*   Extend `ALLOWED_FAD_KEYS` in `crates/engine/src/cmd/ffs.rs` with `"temp_source"` and `"sigma_ys_curve"`, and update `parse_fad_config()` to parse `"scalar" | "station_field"` and `[[temp_k, sigma_ys], ...]`.
*   Emit the temporary PR B1 `results.ffs` warning whenever thermal loads are active without `SecondaryOverride` (removed in PR B2).
*   Include `assessment_temp_k`, `k_mat`, and `sigma_ys` columns in `ffs_csv_table()`.

**Phase 3 Checkpoint (WSL `slot-4`):**
*   `cargo check -p fieldcraft-engine --message-format=short`
*   `cargo test -p fieldcraft-engine --lib --message-format=short`
*   `cargo xtask layers`

---

### Phase 4: UI (`crates/ui-egui`)

#### 12. `crates/ui-egui/src/ffs_panel.rs` (Modify)
*   Add an `egui::ComboBox` for `temp_source` (`Scalar` / `Station field`).
*   Display per-point `assessment_temp_k` (in model display temperature units with Kelvin tooltip), `k_mat` (in stress-intensity display units), and `sigma_ys` (in stress display units) columns alongside existing FAD diagnostics.

**Phase 4 Checkpoint (WSL `slot-4`):**
*   `cargo check -p fieldcraft-ui-egui --message-format=short`

---

### Verification Plan

All Rust/Cargo commands run in WSL (`wsl.exe`) using `slot-4` (`warp3d/develop`):

*   **Compilation & Layering:**
    *   `cargo check -p fieldcraft-solver -p fieldcraft-engine -p fieldcraft-io -p ffs_part9 -p fieldcraft-ui-egui --message-format=short`
    *   `cargo check -p ffs_part9 --target wasm32-unknown-unknown --message-format=short`
    *   `cargo xtask layers`
*   **Unit Tests:**
    *   `cargo test -p fieldcraft-solver --lib --message-format=short`
    *   `cargo test -p fieldcraft-io --lib --message-format=short`
    *   `cargo test -p fieldcraft-io --test formats --message-format=short`
    *   `cargo test -p ffs_part9 --lib --message-format=short`
    *   `cargo test -p fieldcraft-engine --lib --message-format=short`
*   **Static Analysis & Formatting:**
    *   `cargo fmt --all -- --check`
    *   `cargo clippy -p fieldcraft-solver -p fieldcraft-engine -p fieldcraft-io -p ffs_part9 -p fieldcraft-ui-egui --all-targets -- -D warnings`

---

*Drafted with EGM*
