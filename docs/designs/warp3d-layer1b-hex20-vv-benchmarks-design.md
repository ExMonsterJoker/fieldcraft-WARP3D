# PR 3 — Layer 1B Hex20 V&V Benchmarks (Thermal & Follower Tractions)

* **Author:** ExMonsterJoker
* **Status:** Draft
* **Date:** 2026-12-14
* **Repository:** `ExMonsterJoker/fieldcraft-WARP3D` (`warp3d/develop` @ `83b3c18`)
* **Supersedes:** [warp3d-layer1b-hex20-vv-benchmarks-rfc.md](./warp3d-layer1b-hex20-vv-benchmarks-rfc.md)
* **Literature Reference:** Tada, Paris & Irwin (2000), *The Stress Analysis of Cracks Handbook* (SENT $F(0.5) = 2.8246$); API 579-1 / ASME FFS-1 Annex 9B Sec. 9B.5.10 `KCSCLE1` & API 579-2 Examples 9.5/9.8

--------------------------------------------------------------------------------

## Overview

PR 3 adds a test-only 3D 20-node hexahedral (Hex20) verification and validation (V&V) suite for the Layer 1B (thermoelastic fracture and deformed-configuration crack-face follower traction) pipeline introduced in PR 1 and PR 2 ([warp3d-layer1b-thermal-follower-integration-design.md](./warp3d-layer1b-thermal-follower-integration-design.md)):

* `fieldcraft-solver` (structural static/nonlinear equilibrium) → `native_fracture` (engine driver mapping solver state to fracture domains) → `fracture_engine` ($J$-integral and interaction-integral evaluation) → `engine::ffs` / `ffs_part9` (API 579-1 Part 9 Failure Assessment Diagram, FAD, evaluation).

The suite pairs **4 fast non-`#[ignore]` Tier 1 tests across 3 files** (`< 1 s` debug target per test, covering gaps not yet exercised in `cargo test`) with **4 `#[ignore]` Tier 2 release-mode benchmarks** in `crates/engine/tests/vv_layer1b_thermal_follower.rs`:

1. **BM-L1B-01 (Pressurized SENT — Dead vs. Follower + `ffs_part9` `KrSource`):** `CrackTemplate::PlateThrough` (`n_rings/n_sectors/n_phi = 5/6/8` → `1,024` Hex20 elements, $E = 200\text{ GPa}$, $\nu = 0.3$) in plane strain ($u_z = 0$ on all nodes, `crack_sym_midplane` removed, `load_end` traction-free) checking small-strain $K_I$/$J$ against Tada $F(0.5) = 2.8246$, finite-strain `Load::Pressure` (`DeformedFollower`) vs. `Load::Traction` (`ReferenceDead`) divergence at $p/E = 5 \times 10^{-3}$ ($1.0\text{ GPa}$), `InteractionOutcome::Inapplicable` (interaction integrals skipped under finite strain while $J$ remains available), and `engine::ffs` → `ffs_part9` `KrSource::Auto` rejection vs. `KrSource::KjPlaneStrain` acceptance.
2. **BM-L1B-02 (API 579-1 `KCSCLE1` Pipe Axial Crack):** `CrackTemplate::PipeAxial` (API 579-1 internal surface axial cylinder flaw, `5/6/10` → `4,870` Hex20 elements, `Static` only, $E = 200\text{ GPa}$, $\nu = 0.3$) checking internal bore + crack-face pressure and closed-end axial tension $\sigma_x$ against API 579-2 Example 9.5/9.8 ($K_I(90^\circ) = 15.613141\text{ ksi}\sqrt{\text{in}}$; $\varphi = 0^\circ$ logged with $0 < K_I(0^\circ) < K_I(90^\circ)$ sanity check).
3. **BM-L1B-03 (Linear Through-Width Thermal Gradient, $\nabla T \neq 0$):** `PlateThrough` plane-strain mesh ($E = 200\text{ GPa}$, $\nu = 0.3$, $\alpha = 1.2 \times 10^{-5}\text{ K}^{-1}$, $T_{\text{ref}} = 293.15\text{ K}$, `load_end` $u_y = 0$ only) checking Ring 2–5 path independence, `Static` vs. 2-step `NonlinearStatic` (`continues_from` + `Load::Temperature`, never `InitialField::Temperature`) parity, Mode-I energy consistency ($K_{II}, K_{III} \approx 0$ and $J$ vs. $K_I^2/E' \le 1.0\%$), and equivalence to a mesh-matched mechanical crack-face pressure solve.
4. **BM-L1B-04 (Thermal + Crack-Face Pressure Superposition):** `PlateThrough` plane-strain mesh under simultaneous $\Delta T(x)$ ($T_0 = -100\text{ K}$) and crack-face pressure $p = 100\text{ MPa}$ in `Static` (thermal-only, pressure-only, combined) and one combined 2-step small-strain `NonlinearStatic` chain, checking linear $K_I$ superposition and the normalized quadratic $J$ identity.

## The Problem

PR 1 and PR 2 ([warp3d-layer1b-thermal-follower-integration-design.md](./warp3d-layer1b-thermal-follower-integration-design.md)) implemented follower crack-face tractions, small-strain thermal domain integrals, chained `prev_temps` propagation, and `ffs_part9` `k_eff: None` validation, but three verification gaps remain:

1. **No end-to-end 3D Hex20 accuracy and superposition proof:** Existing unit tests verify isolated checks (uniform thermal zero-identity, bore-wall face-load filtering, `FiniteStrain` `Inapplicable`, and Hex8 `prev_temps`), leaving curved pipe cracks (`PipeAxial`), non-uniform $\nabla T \neq 0$ thermal gradients, combined thermal + crack-face superposition, and high-load `DeformedFollower` vs. `ReferenceDead` divergence unverified.
2. **Private `native_fracture` observability:** `StaticSnapshot`, `prepare_domain`, `detect_crack_face_loads`, and `evaluate_all` are private to `crates/engine/src/native_fracture.rs`, and `map_step_result` logs `energy_consistency_rel_err`, `i_mech`, `i_therm`, and `i_face` without storing them on `DomainIntegralResult` or `NativeFractureSolution` (excluded by [warp3d-layer1b-thermal-follower-integration-design.md](./warp3d-layer1b-thermal-follower-integration-design.md)). External integration tests cannot inspect component integrals or `detect_crack_face_loads` directly without duplicating private plumbing or changing production types.
3. **Uncovered Tier 1 CI paths and workstation resource risk:** `crates/ffs_part9/tests/ffs_tests.rs` does not yet test `KrSource::Auto` rejection under elastic `FiniteStrain`, `Session::execute` / `run_native_fracture` `continues_from` `prev_temps` parity lacks an engine-level clamped smoke test, and `PipeAxial` `crack_face` detection lacks a direct check. Meanwhile, running multi-thousand-element Hex20 benchmarks concurrently (or in debug builds) risks exceeding a 12-core / 16 GB workstation budget (`< 4 GB` peak RSS, `< 60 s` per test).

## Goals

* Validate `fieldcraft-solver` → `native_fracture` → `fracture_engine` → `engine::ffs` → `ffs_part9` on `BM-L1B-01` and `fieldcraft-solver` → `native_fracture` → `fracture_engine` on `BM-L1B-02` through `BM-L1B-04` against Tada, API 579-2 Ex. 9.5/9.8, mechanical-equivalent, and superposition targets with zero non-test code changes or schema changes.
* Keep internal component (`i_mech`, `i_therm`, `i_face`), `energy_consistency_rel_err`, and `PipeAxial` `detect_crack_face_loads` assertions inside `crates/engine/src/native_fracture.rs` `#[cfg(test)] mod tests` so `crates/engine/tests/vv_layer1b_thermal_follower.rs` stays strictly on the public engine API.
* Add **4 fast non-`#[ignore]` Tier 1 tests across 3 files** (`< 1 s` debug target) strictly for uncovered gaps:
  1. `KrSource::Auto` (elastic `FiniteStrain` via `ffs_part9::evaluate`) vs. `KrSource::KjPlaneStrain` in `crates/ffs_part9/tests/ffs_tests.rs`.
  2. Combined thermal + crack-face `i_mech`/`i_therm`/`i_face` white-box plumbing on a clamped 6-Hex20 block in `crates/engine/src/native_fracture.rs`.
  3. Mesh-only `PipeAxial` (`5/6/10`) `detect_crack_face_loads` check (verifying `crack_face` acceptance and `bore_wall` exclusion without solving) in `crates/engine/src/native_fracture.rs`.
  4. Clamped 6-Hex20 `continues_from` `prev_temps` parity smoke test in `crates/engine/tests/vv_layer1b_thermal_follower.rs` (keeping `1,024`-element `PlateThrough` strictly in Tier 2).
* Reuse production `mesh.crack` generators (`PlateThrough` and `PipeAxial`) with explicit SI `model.units` (`m-kg-s-N-Pa`) and deterministic temperature grouping well within `MAX_DEFINITIONS = 100_000`.
* Target `< 4 GB` peak RSS and `< 60 s` wall-clock per Tier 2 benchmark on a 12-core / 16 GB workstation.

## Non-Goals

* Modifying any production struct, error type, solver routine, or JSON/binary schema (`DomainIntegralResult`, `NativeFractureSolution`, `contract.rs`, or `crates/ffs_part9/src/`).
* Writing a custom polar Hex20 mesher in `tests/` or generalizing `crates/mesh/src/crack` (including lowering `n_phi >= 8` or changing `PipeAxial` `n_top = 24`).
* Duplicating existing unit tests in `crates/engine/src/native_fracture.rs`, `crates/solver/src/nonlinear.rs`, or `crates/ffs_part9/src/fad/mod.rs`.
* Adding `InitialField::Temperature` support on `NonlinearStatic` (tests use `Material.thermal` and `Load::Temperature` instead, honoring `classify_native_fracture_step`).
* Running live WARP3D 18.5.0 sidecar cross-checks, editing `WARP3D-RUST`, or fixing pre-existing compile errors in `crates/warp3d/tests/`.

## Open Questions

None. All parameters carried forward from [warp3d-layer1b-hex20-vv-benchmarks-rfc.md](./warp3d-layer1b-hex20-vv-benchmarks-rfc.md) and review resolution decisions are pinned below.

## Critical User Journeys (CUJs)

### CUJ 1: Fast Tier 1 CI Verification (`cargo test`)

* **Given**: A developer or CI runner runs standard `cargo test -p fieldcraft-engine` and `cargo test -p ffs_part9` in debug mode.
* **When**: The 4 non-`#[ignore]` Tier 1 tests run across `crates/ffs_part9/tests/ffs_tests.rs`, `crates/engine/src/native_fracture.rs`, and `crates/engine/tests/vv_layer1b_thermal_follower.rs`.
* **Then**: All 4 Tier 1 checks pass without duplicating existing unit tests or running multi-thousand-element Cholesky factorizations.

### CUJ 2: Workstation Release V&V Execution (`--release -- --ignored`)

* **Given**: A developer runs `cargo test -p fieldcraft-engine --release --test vv_layer1b_thermal_follower -- --ignored --test-threads=1 --nocapture` on a 12-core / 16 GB workstation (with optional `FIELDCRAFT_THREADS`).
* **When**: `BM-L1B-01` through `BM-L1B-04` execute sequentially through `Session::execute("model.units" / "mesh.crack", ...)`, `fieldcraft_parallel::with_threads`, `run_native_fracture`, and `evaluate_step_ffs_with_elastic` (`BM-L1B-01`).
* **Then**: Each benchmark prints a complete `BenchmarkReport` (including elapsed seconds and OS peak RSS) before evaluating assertions, drops `NativeFractureSolution` allocations between sub-solves, and finishes under `4 GB` peak RSS and `60 s` wall-clock time.

## Technical Plan (Architecture)

### 1. System Data Flow & White-Box / Black-Box Split

PR 3 introduces zero non-test code changes. Verification splits across two test layers so `NativeFractureSolution` and `DomainIntegralResult` remain untouched:

```text
Tier 1 (fast debug CI, 4 tests across 3 files)
  ├─ crates/ffs_part9/tests/ffs_tests.rs
  │    └─ ffs_part9::evaluate(KrSource::Auto vs. KjPlaneStrain, FiniteStrain)
  ├─ crates/engine/src/native_fracture.rs (#[cfg(test)] mod tests)
  │    ├─ Clamped 6-Hex20: StaticSnapshot + prepare_domain -> evaluate_all()
  │    │    └─ asserts non-zero i_mech, i_therm, i_face & energy_consistency_rel_err
  │    └─ PipeAxial 5/6/10 mesh-only: detect_crack_face_loads() -> ["crack_face"]
  └─ crates/engine/tests/vv_layer1b_thermal_follower.rs (clamped 6-Hex20 block)
       └─ run_native_fracture() -> Static vs. 2-step NonlinearStatic (prev_temps)

Tier 2 (release V&V, #[ignore], --test-threads=1, < 4 GB / < 60 s)
  └─ crates/engine/tests/vv_layer1b_thermal_follower.rs (BM-L1B-01..04)
       ├─ SOLVE_LOCK Mutex<()> + debug warning + fieldcraft_parallel::with_threads
       ├─ Session::execute("model.units" -> "m-kg-s-N-Pa") + "mesh.crack"
       ├─ configure plane strain (u_z = 0) / SI loads / quantized T(x) buckets
       ├─ run_native_fracture(&session.model, ..., &solver_limits)
       ├─ evaluate_step_ffs_with_elastic (BM-L1B-01 FAD check)
       └─ print BenchmarkReport (with time + RSS) -> drop(solution) -> assert
```

### 2. Shared Test Fixtures, Meshing & Quotas

* **SI Unit Initialization & Production Crack Mesh Reuse:** `Session::default()` initializes display units to `mm-t-s-N-MPa`, and `Session::execute("mesh.crack", ...)` converts inputs from `self.input_units()` to SI. Every `Session` test therefore executes `model.units` (`"system": "m-kg-s-N-Pa"`) before calling `mesh.crack` with SI dimensions. Both `PlateThrough` (BM-L1B-01/03/04: `width = 1.0`, `height = 2.0`, `t = 0.2`, `a = 0.5`, `5/6/8` → `1,024` Hex20 elements) and `PipeAxial` (BM-L1B-02: API 579-2 dimensions converted strictly from `in`/`psi` to SI `m`/`Pa`, `5/6/10` → `4,870` Hex20 elements with `n_top = 24`) run through `Session::execute("mesh.crack", ...)`.
* **Plane-Strain Setup (`PlateThrough`):** Removing `crack_sym_midplane` and constraining $u_z = 0$ on all nodes switches `has_front_normal_symmetry` to `false` while `crack_sym_plane` keeps `SymmetryPlane::CrackPlaneX2` (`2.0` symmetry factor). `CrackFunctionType::Pointwise` yields all 9 corner stations along the front, and `CrackFunctionType::FrontAverage` yields the single front-averaged result. `crack_fix_rigid` (`u_x = 0` at `(width, 0, 0)`) stays intact; `load_end` is traction-free in BM-L1B-01 and constrained in $u_y = 0$ only ($u_x$ free) in BM-L1B-03/04.
* **Temperature Field Discretization & `prev_temps` Chain:** Quantized $x$-coordinate node grouping produces ~500–900 unique `Set` / `Load::Temperature` pairs on `PlateThrough` (`< 1%` of `MAX_DEFINITIONS = 100_000`) and avoids `temperature_loads()` `1e-12` float collisions. `Material.thermal` sets `reference_temperature: 293.15` (`K`) and $\alpha = 1.2 \times 10^{-5}\text{ K}^{-1}$. For 2-step `NonlinearStatic` parity checks, Step 1 applies `Load::Temperature` `T(x) = 293.15 + ΔT(x)` (never `InitialField::Temperature`, which `classify_native_fracture_step` rejects on `NonlinearStatic`), and Step 2 (`continues_from`) holds `Load::Temperature` `T(x)` (plus `p` in BM-L1B-04). The BM-L1B-03c mechanical-equivalent case uses a separate `Model` instance.
* **`PipeAxial` Orientation & Crack-Face Pressure Guard:** `PipeAxialDomain` aligns the pipe axis along **$X$** (`sym_midplane` at $x = 0$ corresponds to $\varphi = 90^\circ$; `load_end` at $x = L$; `bore_wall` at $\text{hypot}(y, z) = R_i$ corresponds to $\varphi = 0^\circ$). `detect_crack_face_loads()` checks every face in a `Load::Pressure` set against `centroid_off <= 1.0e-5`, vertex offset `<= 1.0e-4`, and normal alignment `>= 0.999`. BM-L1B-02 attaches `bore_wall` and `crack_face` as two separate `Load::Pressure` items and applies closed-end axial tension $\sigma_x = p R_i^2 / (R_o^2 - R_i^2)$ on `load_end` along $+x$. Because crack-face pressure ($275\text{ psi}$) is only $\sim 1.65\%$ of Lamé bore hoop stress ($\sim 60.50 p$ at $R_i/t = 60$), a black-box $2.0\%$ API 579-2 match cannot prove `crack_face` is active; instead, `native_fracture.rs` Tier 1 verifies `detect_crack_face_loads` on the `PipeAxial` `5/6/10` mesh directly without a second Cholesky solve.

### 3. Benchmark Matrix

| ID | Procedure & Mesh | Material / Loads / BCs | Verification Targets | Guardrails |
| :--- | :--- | :--- | :--- | :--- |
| **BM-L1B-01** | `Static` (`Pointwise` + `FrontAverage`) & `NonlinearStatic` (`PlateThrough` `5/6/8`, `1,024` elems) | $E = 200\text{ GPa}$, $\nu = 0.3$; `load_end` traction-free; $p = 20\text{ MPa}$ small-strain; $p/E = 5\times 10^{-3}$ ($1.0\text{ GPa}$) high-load | $K_I$ vs. Tada $F(0.5) = 2.8246$ ($\le 2.0\%$); `FrontAverage` vs. 9-station mean ($\le 0.5\%$); $J$ vs. $K_I^2/E' \le 2.0\%$; Ring 2–5 spread $\le 1.5\%$; `DeformedFollower` vs. `ReferenceDead` $\lvert J_{\text{fol}} - J_{\text{dead}}\rvert / J_{\text{dead}} > 1.0\%$; `InteractionOutcome::Inapplicable`; `evaluate_step_ffs_with_elastic` `KrSource::Auto` `Err("fad/kr_source")` vs. `KjPlaneStrain` `Ok` | `rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`; stepping `initial_increment = 0.1`, `min_increment = 1e-4`, `max_increments = 50`, `max_iterations = 25`; log `stats`, `increments`, `iterations`, `warnings` |
| **BM-L1B-02** | `Static` only (`PipeAxial` `5/6/10`, `4,870` elems) | $E = 200\text{ GPa}$, $\nu = 0.3$; $p = 275\text{ psi}$ on separate `bore_wall` & `crack_face`; closed-end $\sigma_x = p R_i^2 / (R_o^2 - R_i^2)$ along $+x$ (SI) | $K_I(90^\circ)$ vs. $15.613141\text{ ksi}\sqrt{\text{in}}$ ($\le 2.0\%$); Ring 2–5 spread $\le 1.5\%$; $\varphi = 0^\circ$ log-only ($\%$ diff vs. $5.426083\text{ ksi}\sqrt{\text{in}}$ + $0 < K_I(0^\circ) < K_I(90^\circ)$) | `rings: Some(5)`, `ring_start: Some(1)`; `fieldcraft_solver::Limits.max_factor_entries = 250_000_000`; log `curvature_clamped` (clamping threshold `0.096`, `false` at `0.05`) |
| **BM-L1B-03** | `Static` & 2-step `NonlinearStatic` (`PlateThrough` `5/6/8`) | $E = 200\text{ GPa}$, $\nu = 0.3$, $\alpha = 1.2\times 10^{-5}\text{ K}^{-1}$, $T_{\text{ref}} = 293.15\text{ K}$; `load_end` $u_y = 0$ only; $T(x) = T_{\text{ref}} + T_0(1 - 2x/W)$, $T_0 = -100\text{ K}$ | Ring 2–5 spread $\le 1.0\%$; `Static` vs. 2-step `NonlinearStatic` $\le 10^{-10}$; Mode-I $\lvert K_{II}\rvert/\lvert K_I\rvert < 10^{-6}$, $\lvert K_{III}\rvert/\lvert K_I\rvert < 10^{-6}$, and $J$ vs. $K_I^2/E' \le 1.0\%$; mechanical-equivalent solve $\le 1.0\%$ | `rings: Some(5)`, `ring_start: Some(1)`; quantized $x$-buckets; separate `Model` for mechanical equivalent with per-$x$-column `Load::Pressure` on `crack_face` |
| **BM-L1B-04** | 3 `Static` (`therm`, `face`, `comb`) + 1 combined 2-step `NonlinearStatic` (`PlateThrough` `5/6/8`) | Same thermal constants & `load_end` $u_y = 0$ only; simultaneous $\Delta T(x)$ ($T_0 = -100\text{ K}$) + `crack_face` $p = 100\text{ MPa}$ | $\lvert K_{\text{comb}} - (K_{\text{therm}} + K_{\text{face}})\rvert / K_{\text{comb}} < 10^{-10}$; quadratic $J$: $\lvert J_{\text{comb}} - (J_{\text{therm}} + J_{\text{face}} + 2\sqrt{J_{\text{therm}} J_{\text{face}}})\rvert / J_{\text{comb}} \le 10^{-4}$; `NonlinearStatic` Step 2 vs. `Static` `comb` $\le 10^{-10}$ | `rings: Some(5)`, `ring_start: Some(1)`; $p = 100\text{ MPa}$ avoids $0/0$ cancellation against $\approx 343\text{ MPa}$ thermal stress; positive $J$ guards (`> 0`) |

## Risks & Limits

* **High-Load SVK & Follower-Stiffness Convergence (`BM-L1B-01`):** `Problem::evaluate` symmetrizes follower load stiffness via `half(&kl, ...)`, and Ring-1 wedges risk Total Lagrangian SVK inversion ($\det F \to 0$) at $p/E \ge 10^{-2}$. *Mitigation:* Pin $p/E = 5 \times 10^{-3}$ ($1.0\text{ GPa}$) with explicit stepping (`initial_increment = 0.1`, `min_increment = 1e-4`, `max_increments = 50`, `max_iterations = 25`); `p/E` may be raised up to $10^{-2}$ only if profiled divergence in `--release` is below `1%`.
* **`PipeAxial` Circumferential Aspect Ratio & Factor Memory (`BM-L1B-02`):** `PipeAxial` hardcodes `n_top = 24` ($R_i/t = 60$); `5/6/10` (`4,870` Hex20) is pinned for `Static` only under `max_factor_entries = 250_000_000` and `SOLVE_LOCK`. No fallback refinement (`n_phi = 12` / `QuarterPoint`) is carried—if `5/6/10` exceeds `2.0%`, fail and investigate separately.
* **Silent `detect_crack_face_loads()` Rejection (`BM-L1B-02`):** Because crack-face pressure is only $\sim 1.65\%$ of Lamé bore hoop stress at $R_i/t = 60$, a `2.0%` black-box match cannot catch silent `crack_face` rejection. *Mitigation:* A Tier 1 mesh-only test in `native_fracture.rs` calls `detect_crack_face_loads` directly on `PipeAxial` `5/6/10` without running a linear solve.
* **Retained Nonlinear Step Memory (`BM-L1B-01`/`03`/`04`):** `every_step: None` (already `false` by default) only skips intermediate domain-integral evaluations; `StaticResult.nonlinear.frames` and `NativeFractureSolution.ancestor_results` stay in RAM until `drop(solution)` executes between sub-solves.
* **Thermal Definition Quotas (`BM-L1B-03`/`04`):** Quantized $x$-buckets keep `PlateThrough` `5/6/8` definitions (~500–900 sets/loads) under `MAX_DEFINITIONS = 100_000`, and `BM-L1B-03c` uses an isolated `Model` instance.

## Alternatives Considered

### Alternative 1: Non-Serialized Diagnostic Field on `NativeFractureSolution` or `log::Log` Sink (Observability)

* **Pros:** Allows `crates/engine/tests/vv_layer1b_thermal_follower.rs` to inspect `i_mech`, `i_therm`, `i_face`, and `energy_consistency_rel_err` directly through `run_native_fracture()` without splitting component checks into `native_fracture.rs`.
* **Cons:** Adding a diagnostic sidecar field changes `NativeFractureSolution` (a production struct, excluded by [warp3d-layer1b-thermal-follower-integration-design.md](./warp3d-layer1b-thermal-follower-integration-design.md)), while a process-global `log::Log` sink couples test assertions to unstable `log::debug!` / `log::info!` string formatting and collides with parallel test runners.
* **Reason for Rejection:** White-box `#[cfg(test)]` tests inside `crates/engine/src/native_fracture.rs` inspect `PreparedDomain::evaluate_all` and `detect_crack_face_loads` directly with zero non-test code changes, while Mode-I energy consistency on `PlateThrough` maps directly to public `J` vs. `K_I^2/E'` with `K_II, K_III ≈ 0`.

### Alternative 2: Bespoke 1-Layer Polar Hex20 Mesher in `tests/` (SENT Benchmarks)

* **Pros:** Produces a smaller ~200–350 element single-layer plane-strain SENT mesh, cutting debug/release solve time compared to `1,024` elements.
* **Cons:** Requires writing and maintaining 200–350 LOC of custom node/element generation, `+1` ID indexing, crack-face set wiring, and Jacobian/conformity verification inside `tests/`, bypassing `Session::execute("mesh.crack", ...)`.
* **Reason for Rejection:** `CrackTemplate::PlateThrough` (`5/6/8`, $u_z = 0$, `crack_sym_midplane` removed) already generates the SENT geometry and canonical sets (`crack_face`, `load_end`, `sym_crack_plane`, `fix_rigid_z`) through the production `mesh.crack` command.

### Alternative 3: `QuarterPoint` Midside Nodes by Default on BM-L1B-02 (`PipeAxial`)

* **Pros:** Improves near-tip $1/\sqrt{r}$ strain representation for LEFM stress intensity factor accuracy on coarse crack-tube meshes.
* **Cons:** Alters finite-strain/EPFM defaults and breaks consistency with the `Midpoint` baseline across the Layer 1B suite.
* **Reason for Rejection:** Keep `Midpoint` on `5/6/10` (`Static` only) as the pinned baseline across all four benchmarks without unbenchmarked fallback branches.

### Alternative 4: Placing All PR 3 Tests Behind `#[ignore]`

* **Pros:** Keeps `cargo test` fast with zero new debug tests.
* **Cons:** Leaves uncovered PR 1/PR 2 wiring—`KrSource::Auto` rejection under elastic `FiniteStrain`, `i_mech`/`i_therm`/`i_face` plumbing, `PipeAxial` `detect_crack_face_loads`, and `continues_from` `prev_temps` parity—unexercised on standard CI runs.
* **Reason for Rejection:** Adding 4 targeted `< 1 s` non-`#[ignore]` Tier 1 tests across 3 files protects uncovered wiring continuously without duplicating unit tests already in `native_fracture.rs`, `solver/src/nonlinear.rs`, or `ffs_part9/src/fad/mod.rs`.

--------------------------------------------------------------------------------

## Non-Functional Requirements

* **Performance & Memory Budget:** Tier 1 tests target `< 1 s` each in debug mode. Each Tier 2 `#[ignore]` benchmark (`--release -- --ignored --test-threads=1`) targets `< 4 GB` peak RSS and `< 60 s` wall-clock on a 12-core / 16 GB workstation.
* **Workstation Protection & Concurrency:** A process-local `SOLVE_LOCK: Mutex<()>` serializes full-size solves even if `--test-threads=1` is omitted; `fieldcraft_parallel::with_threads(threads, ...)` applies `FIELDCRAFT_THREADS` (defaulting to `fieldcraft_parallel::default_threads()`); `fieldcraft_solver::Limits { max_factor_entries: 250_000_000, ..Limits::default() }` caps sparse factor memory; `every_step: None` avoids intermediate domain-integral evaluations; and explicit `drop(solution)` frees `StaticResult.nonlinear.frames` and `ancestor_results` between sub-solves.
* **Determinism & Isolation:** Each benchmark builds an isolated `Session`/`Model` initialized to SI (`model.units` = `m-kg-s-N-Pa`), uses deterministic integer temperature grouping, and builds `BM-L1B-03c` in a separate `Model` instance.
* **Diagnostic Actionability:** Every Tier 2 benchmark logs a `#[cfg(debug_assertions)]` warning if run in debug mode, records `std::time::Instant` elapsed duration and OS peak RSS (zero-`unsafe` Linux `/proc/self/status` `VmHWM`; `None` / `n/a` on Windows), prints `BenchmarkReport` before evaluating assertions (so failures surface full context without `--nocapture`), and unwraps `Option` diagnostics with `.expect(...)` rather than `if let Some`.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `crates/ffs_part9/tests/ffs_tests.rs` (Modify)

* **Type / Scope:** Integration test (`ffs_part9`).
* **Rationale:** Covers the missing `KrSource::Auto` (elastic `FiniteStrain` via public `ffs_part9::evaluate`) rejection path without duplicating `KrSource::ElasticKi` unit coverage already in `crates/ffs_part9/src/fad/mod.rs`.
* **Proposed Changes:**
  * Add one `< 1 s` non-`#[ignore]` test `finite_strain_auto_kr_source_rejects_and_kj_plane_strain_succeeds`:
    * Reuse `default_material(None)` (`has_plasticity: false`, `sigma_ys: Some(400.0e6)`) and `single_step_series` (`kinematics: KinematicsMode::FiniteStrain`) with a `StationSample` containing `RingSample { ring: 2, j: 1.5e4, k_i: None, k_ii: None, k_iii: None, t_11: None, t_33: None }`.
    * Set `FadConfig { option: FadOption::Option1, lr_input: LrInput::DirectLoadRatio { l_r_full: 0.5 }, toughness: ToughnessInput::KMat { value: 100.0e6 }, kr_source: KrSource::Auto, .. }`.
    * Call `ffs_part9::evaluate(&input)` and assert `Err(err)` with `err.path.as_deref() == Some("fad/kr_source")` and `err.message.contains("KjPlaneStrain")`.
    * Switch `kr_source` to `KrSource::KjPlaneStrain`, re-call `ffs_part9::evaluate(&input)`, and assert `Ok(report)` where `let verdict = report.fad.as_ref().expect("fad").active_verdict.as_ref().expect("active_verdict");` has `verdict.k_r.is_finite() && verdict.k_r > 0.0` and `verdict.kr_source_used == KrSource::KjPlaneStrain`.

#### 2. `crates/engine/src/native_fracture.rs` (Modify — `#[cfg(test)] mod tests` Only)

* **Type / Scope:** White-box unit tests inside `fieldcraft-engine` (`#[cfg(test)] mod tests`, zero non-test code changes).
* **Rationale:** `StaticSnapshot`, `collect_halo_element_props`, `prepare_domain`, `detect_crack_face_loads`, and `PreparedNativeDomain::evaluate_all` are private to `native_fracture.rs`, and `map_step_result` drops `energy_consistency_rel_err`, `i_mech`, `i_therm`, and `i_face` after logging.
* **Proposed Changes:**
  * Extract a shared `build_six_hex20_cracked_block(...)` helper from `nakamura_parks_uniform_thermal_expansion_zero_identity` (`crates/engine/src/native_fracture.rs:L1396-L1570`, spanning $x \in [0, 1.5]$, $y \in [-0.5, 0.5]$, $z \in [0, 1.0]$) so fixture geometry is not duplicated.
  * Add **2 fast non-`#[ignore]` white-box tests**:
    1. `evaluate_all_combined_thermal_and_face_pressure_reports_nonzero_components`: Build the 6-Hex20 block with $E = 200\text{ GPa}$, $\nu = 0.3$, $\alpha = 1.2 \times 10^{-5}\text{ K}^{-1}$, `reference_temperature: 293.15`, **clamped** BCs (`u_y = 0` on $y = \pm 0.5$, `u_z = 0` on all nodes, `u_x = 0` on $x = 1.5$), a `"crack_face"` face set on $y = 0, x \in [0, 0.5]$ (elements `1` and `3`, matching `detect_crack_face_loads` tolerances), `Load::Pressure { set: "crack_face".into(), magnitude: 100.0e6 }`, and per-$x$-column `Load::Temperature` for $T(x) = 293.15 - 100.0(1 - 2x/1.5)$. Resolve via `let resolved = model.resolve()?;`, configure `CrackFrontSpec { set: "front".into(), normal: Some([0.0, 1.0, 0.0]), rings: Some(2), interaction_integral: Some(true), function_type: CrackFunctionType::Pointwise, .. }`, solve via `solve_static`, build `prepare_domain`, `collect_halo_element_props`, and `StaticSnapshot::new(&model, 1, 1.0, Some(&static_result), &elem_props, &BTreeMap::new())`, and call `prep.domain.evaluate_all(&snap, StepMetadata { step_index: 0 })`. Assert `InteractionOutcome::Computed(ir)` yields `ir.energy_consistency_rel_err.expect(...) < 0.25` and Ring 2 `[f64; 4]` $L_2$ norms (`iter().map(|v| v * v).sum::<f64>().sqrt()`) of `i_mech.expect(...)`, `i_therm.expect(...)`, and `i_face.expect(...)` each `> 1.0e-6`.
    2. `detect_crack_face_loads_accepts_pipe_axial_crack_face_and_ignores_bore_wall`: Run `Session::execute("model.units", &json!({ "system": "m-kg-s-N-Pa" }))` and `Session::execute("mesh.crack", ...)` for `PipeAxial` (`5/6/10`, SI dimensions), attach `bore_wall` and `crack_face` as separate `Load::Pressure` loads on a `Static` step, call `model.resolve()` and `detect_crack_face_loads(&model, &resolved, step, &corners, normal)` (zero linear solve), and assert the returned `Vec<String>` equals `vec!["crack_face"]`.

#### 3. `crates/engine/tests/vv_layer1b_thermal_follower.rs` (Create)

* **Type / Scope:** Integration test & release V&V benchmark binary (`fieldcraft-engine`).
* **Rationale:** Exercises `Session::execute` (`model.units`, `mesh.crack`) → `fieldcraft_parallel::with_threads` → `run_native_fracture` (`fieldcraft-solver` + `fracture_engine`) → `evaluate_step_ffs_with_elastic` (`BM-L1B-01`) across 1 Tier 1 smoke test and 4 `#[ignore]` Tier 2 benchmarks (`ffs_part9 = { workspace = true }` is already in `crates/engine/Cargo.toml:L27`).
* **Proposed Changes:**
  * **Shared Helpers (private to this test file):**
    * `SOLVE_LOCK: Mutex<()>` and `benchmark_limits() -> fieldcraft_solver::Limits`: serialize full-size solves even if `--test-threads=1` is omitted, returning `fieldcraft_solver::Limits { max_factor_entries: 250_000_000, ..Default::default() }`. `thread_count()` reads `FIELDCRAFT_THREADS` (fallback `fieldcraft_parallel::default_threads()`) for `fieldcraft_parallel::with_threads`.
    * `warn_if_debug()`: emits an `eprintln!` warning under `#[cfg(debug_assertions)]` at the start of every `#[ignore]` test.
    * `BenchmarkReport`: captures `mesh.crack` JSON summary (`nodes`, `elements`, `a_over_t`, `r_box_over_a`, `curvature_clamped`), Ring 1 through outer ring $J$/$K_I$, step/increment/iteration counts (`step_numbers.len()`, `static_result.stats`, `nonlinear.increments.len()`, `nonlinear.frames.len()`, `nonlinear.iterations`), `static_result.warnings` / `solution.warnings`, elapsed wall-clock seconds (`std::time::Instant`), and OS peak RSS, printing via `println!` **before** assertions.
    * `new_si_session() -> Session`: creates `Session::default()` and runs `session.execute("model.units", &json!({ "system": "m-kg-s-N-Pa" }))` so all subsequent inputs are interpreted in SI.
    * `build_plate_through_plane_strain(...)`: calls `Session::execute("mesh.crack", &json!({ "template": "plate_through", "wall_side": "id", "a": 0.5, "t": 0.2, "width": 1.0, "height": 2.0, "tip_connectivity": "untied", "midside_position": "midpoint", "n_rings": 5, "n_sectors": 6, "n_phi": 8, "phi_clustering": 1.0 }))` (`1,024` elements), sets $E = 200\text{ GPa}$, $\nu = 0.3$, $\alpha = 1.2 \times 10^{-5}\text{ K}^{-1}$, `reference_temperature: 293.15`, removes `crack_sym_midplane`, constrains $u_z = 0$ across all nodes (preserving `CrackPlaneX2`), and configures `load_end` per test (`traction-free` or $u_y = 0$ only with $u_x$ free).
    * `apply_nodal_temperature_field(...)`: groups nodes by integer key `(x * 1e12).round() as i64` and emits per-bucket `Set` + `Load::Temperature` definitions for $T(x) = T_{\text{ref}} + T_0(1 - 2x/W)$ ($T_0 = -100\text{ K}$).
    * `run_and_drop(...)`: wraps `run_native_fracture(&session.model, step, Some(&crack), predecessor, &benchmark_limits())` inside `fieldcraft_parallel::with_threads(thread_count(), || ...)`, builds and prints `BenchmarkReport`, extracts asserted metrics, and calls `drop(solution)` before returning.
  * **Tier 1 Smoke Test (non-`#[ignore]`, `< 1 s` debug):**
    * `tier1_continues_from_prev_temps_parity_smoke`: creates a clamped 6-Hex20 synthetic cracked block ($x \in [0, 1.5]$, $y \in [-0.5, 0.5]$, $z \in [0, 1.0]$, $W = 1.5\text{ m}$, `u_y = 0` on $y = \pm 0.5$, `u_z = 0` on all nodes, `u_x = 0` on $x = 1.5$, $E = 200\text{ GPa}$, $\nu = 0.3$, $\alpha = 1.2 \times 10^{-5}\text{ K}^{-1}$, $T(x) = 293.15 - 100.0(1 - 2x/1.5)$) on an SI `Session`, runs `run_native_fracture` with `CrackFrontSpec { set: "front".into(), normal: Some([0.0, 1.0, 0.0]), rings: Some(2), interaction_integral: Some(true), function_type: CrackFunctionType::Pointwise, .. }`, compares `Static` against a 2-step small-strain `NonlinearStatic` chain (Step 1 applies `Load::Temperature` `T(x)`; Step 2 `continues_from` Step 1 holding `Load::Temperature` `T(x)`), asserts non-zero floors (`j_mean > 1.0e2`, `k_i_mean > 1.0e6`), and asserts `Static` vs. Step 2 $J$/$K_I$ relative parity `<= 1.0e-10`.
  * **Tier 2 Release Benchmarks (`#[ignore = "Release V&V benchmark; run with --release -- --ignored --test-threads=1"]`):**
    * `bm_l1b_01_pressurized_sent_dead_vs_follower`: runs small-strain `Static` (`Load::Pressure { set: "crack_face".into(), magnitude: 20.0e6 }`, `load_end` traction-free, `rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`, `every_step: None`) twice—once with `Pointwise` (asserting all 9 stations vs. Tada $F(0.5) = 2.8246$ within $\le 2.0\%$, $J$ vs. $K_I^2/E' \le 2.0\%$, and Ring 2–5 spread $\le 1.5\%$) and once with `FrontAverage` (asserting agreement with the 9-station `Pointwise` mean within $\le 0.5\%$); then runs finite-strain `NonlinearStatic` (`nonlinear_geometry: true`, `initial_increment: 0.1`, `min_increment: 1e-4`, `max_increments: 50`, `max_iterations: 25`, `rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`, `function_type: CrackFunctionType::Pointwise`, `every_step: None`) at $p = 1.0\text{ GPa}$ ($p/E = 5 \times 10^{-3}$) comparing `Load::Pressure { set: "crack_face".into(), magnitude: 1.0e9 }` (`DeformedFollower`) vs. `Load::Traction { set: "crack_face".into(), vector: [0.0, 1.0e9, 0.0] }` (`ReferenceDead`), asserting $\lvert J_{\text{follower}} - J_{\text{dead}}\rvert / J_{\text{dead}} > 0.01$, `d.k_i_mean.is_none()`, `solution.warnings.iter().any(|w| w.contains("interaction integral skipped") && w.contains("finite_strain"))`, and `evaluate_step_ffs_with_elastic` (`FadConfig` with `FadOption::Option1`, `LrInput::DirectLoadRatio { l_r_full: 0.5 }`, `ToughnessInput::KMat { value: 100.0e6 }`, `sigma_ys: Some(400.0e6)`) returning `Err(err)` with `err.path.as_deref() == Some("fad/kr_source")` for `KrSource::Auto` vs. `Ok` with `verdict.kr_source_used == KrSource::KjPlaneStrain` for `KrSource::KjPlaneStrain`.
    * `bm_l1b_02_api579_kcscle1_pipe_axial`: converts API 579-2 Ex. 9.5/9.8 dimensions (`r_i = 60 in`, `t = 1.0 in`, `a = 0.20 in`, `c = 1.60 in`, `length = 20 in`) and loads (`p = 275 psi`) strictly to SI on `new_si_session()`, generates `PipeAxial` via `Session::execute("mesh.crack", &json!({ "template": "pipe_axial", "wall_side": "id", "a": .., "c": .., "t": .., "r_i": .., "length": .., "tip_connectivity": "untied", "midside_position": "midpoint", "n_rings": 5, "n_sectors": 6, "n_phi": 10, "phi_clustering": 1.0 }))` (`4,870` Hex20 elements, $E = 200\text{ GPa}$, $\nu = 0.3$), attaches `bore_wall` and `crack_face` as two separate `Load::Pressure` items (`magnitude = p`) plus closed-end axial tension $\sigma_x = p R_i^2 / (R_o^2 - R_i^2)$ via `Load::Pressure { set: "load_end".into(), magnitude: -sigma_x }`, logs `curvature_clamped` from `mesh.crack` JSON, runs **`Static` only** (`rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`, `function_type: CrackFunctionType::Pointwise`, `every_step: None`), identifies $\varphi = 90^\circ$ (`focus_node` on `sym_midplane`, $x = 0$) and $\varphi = 0^\circ$ (`focus_node` on `bore_wall`, $\text{hypot}(y, z) = r_i$), asserts $K_I(90^\circ)$ within $2.0\%$ of $15.613141\text{ ksi}\sqrt{\text{in}}$ and Ring 2–5 spread $\le 1.5\%$, and logs $\varphi = 0^\circ$ $\%$ diff vs. $5.426083\text{ ksi}\sqrt{\text{in}}$ with sanity check $0 < K_I(0^\circ) < K_I(90^\circ)$.
    * `bm_l1b_03_linear_thermal_gradient`: runs constrained `PlateThrough` (`5/6/8`, `load_end` $u_y = 0$ only, $T(x) = 293.15 + T_0(1 - 2x/W)$, $T_0 = -100\text{ K}$) in `Static` and 2-step small-strain `NonlinearStatic` (Step 1 `T(x)` → Step 2 `continues_from` holding `T(x)`) with `rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`, `function_type: CrackFunctionType::Pointwise`, `every_step: None`, checking Ring 2–5 spread $\le 1.0\%$, Mode-I purity ($\lvert K_{II}\rvert / \lvert K_I\rvert < 10^{-6}$, $\lvert K_{III}\rvert / \lvert K_I\rvert < 10^{-6}$) and $J$ vs. $K_I^2/E' \le 1.0\%$, and `Static` vs. Step 2 parity $\le 10^{-10}$; builds a separate `Model` for the mesh-matched mechanical crack-face equivalent (BM-L1B-03c), grouping `crack_face` element faces into **per-$x$-column** `Set` + `Load::Pressure` items (~16 columns on `5/6/8`, well below `MAX_DEFINITIONS = 100_000`; `apply_consistent_face_tractions` is not used because it emits nodal `Load::Force` items ignored by `detect_crack_face_loads()`) evaluated at each column centroid using $\sigma_{yy}^0(x_c) = -\frac{E\alpha}{1-\nu}\Delta T(x_c)$, and asserts $K_I$/$J$ equivalence $\le 1.0\%$.
    * `bm_l1b_04_thermal_plus_pressure_superposition`: runs constrained `PlateThrough` (`5/6/8`, `load_end` $u_y = 0$ only, `rings: Some(5)`, `ring_start: Some(1)`, `interaction_integral: Some(true)`, `function_type: CrackFunctionType::Pointwise`, `every_step: None`) for **3 `Static` solves** (`therm`: $\Delta T(x)$, `face`: `crack_face` $p = 100\text{ MPa}$, `comb`: $\Delta T(x) + p$) plus **1 combined 2-step `NonlinearStatic` solve** (Step 1 `T(x)` → Step 2 `continues_from` holding `T(x)` + $p$), verifying $J_{\text{therm}} > 0, J_{\text{face}} > 0, J_{\text{comb}} > 0$, $\lvert K_{\text{comb}} - (K_{\text{therm}} + K_{\text{face}})\rvert / K_{\text{comb}} < 10^{-10}$, $\lvert J_{\text{comb}} - (J_{\text{therm}} + J_{\text{face}} + 2\sqrt{J_{\text{therm}} J_{\text{face}}})\rvert / J_{\text{comb}} \le 10^{-4}$ (accounting for the $\sim 1.28 \times 10^{-5}$ discrete Hex20 domain-integral vs. $K_I^2/E'$ residual), and `NonlinearStatic` Step 2 vs. `Static` `comb` parity $\le 10^{-10}$.

### Recorded Tier 2 Release Results (WSL 2 `slot-4`)

Executed sequentially via `cargo test -p fieldcraft-engine --release --test vv_layer1b_thermal_follower -- --ignored --test-threads=1 --nocapture` (`4 passed; 0 failed` in `55.34 s` total, max `VmHWM` `1,710.68 MiB` / `1751740 KiB` < `4 GB`):

* **`BM-L1B-01`:** Small-strain `Static` (`Pointwise` `1.287 s`, `FrontAverage` `1.065 s`, `J = 2.260e4`, `K_I = 7.069e7`), finite-strain `Dead` (`12.700 s`, `nl_inc=6`, `nl_iters=19`, `355.46 MiB`, `J = 5.458e7`) vs. `Follower` (`17.825 s`, `nl_inc=6`, `nl_iters=27`, `396.63 MiB`, `J = 5.393e7`), `KrSource::Auto` rejected (`fad/kr_source`) and `KrSource::KjPlaneStrain` accepted.
* **`BM-L1B-02`:** `PipeAxial` `5/6/10` (`4,870` elems, `65,271` eqs) in `14.326 s`, `1,710.68 MiB`, `curvature_clamped=false`, `K_I(90°) = 15.7021 ksi√in` (`0.570%` vs. `15.613141`), `spread_90 = 0.063%`, `K_I(0°) = 7.5074 ksi√in` (`+38.36%`).
* **`BM-L1B-03`:** `Static` (`0.721 s`, `J = 2.075e5`, `K_I = 2.1354e8`), `NL2` (`1.546 s`, `<= 10^{-10}` parity), and `MechEquiv` (`0.737 s`, `J = 2.077e5`, `K_I = 2.1363e8`, `~0.04%` diff).
* **`BM-L1B-04`:** `ThermOnly` (`0.739 s`), `FaceOnly` (`0.742 s`), `CombinedStatic` (`0.671 s`, `J = 6.021e5`, `K_I = 3.6481e8`), and `CombNL2` (`1.466 s`, `<= 10^{-10}` parity); linear $K_I$ superposition `< 10^{-10}` and quadratic $J$ residual `1.282e-5 <= 10^{-4}`.

### Verification Plan

* **Tier 1 (Fast Debug CI — runs on every PR/local check):**
  * `cargo test -p ffs_part9 --message-format=short`
  * `cargo test -p fieldcraft-engine --no-default-features --lib --message-format=short`
  * `cargo test -p fieldcraft-engine --no-default-features --test vv_layer1b_thermal_follower --message-format=short`
  * `cargo test -p fieldcraft-engine --features warp3d --lib --message-format=short` (verifies `warp3d`-enabled `--lib` compilation alongside `--no-default-features`, without running `crates/warp3d/tests/`)
* **Tier 2 (Release V&V Benchmarks — workstation sequential run):**
  * `cargo test -p fieldcraft-engine --release --test vv_layer1b_thermal_follower -- --ignored --test-threads=1 --nocapture`
  * Confirm printed `BenchmarkReport` peak RSS `< 4 GB` and elapsed wall-clock `< 60 s` per benchmark (`BM-L1B-01`..`BM-L1B-04`).
* **Static Analysis, Formatting & Layering:**
  * `cargo fmt --all --check`
  * `cargo clippy -p ffs_part9 -p fieldcraft-engine --all-targets -- -D warnings`
  * `cargo xtask layers`
