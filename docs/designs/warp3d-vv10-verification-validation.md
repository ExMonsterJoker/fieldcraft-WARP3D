# ASME V&V 10.1-2012 Verification and Validation Package for `fieldcraft-WARP3D`

*   **Author:** ExMonsterJoker
*   **Status:** Proposed
*   **Date:** 2026-12-04

--------------------------------------------------------------------------------

## Overview

`fieldcraft-WARP3D` (fork branch `warp3d/develop`) translates parametric 3D surface cracks into finite element models, runs WARP3D 18.5.0 as an external black-box fracture solver, parses domain-integral and nodal outputs, and evaluates API 579-1 / ASME FFS-1 Part 9 Option 3 Failure Assessment Diagrams (FADs):

`mesh.crack` (`Hex20` crack-tube mesher) -> `.inp` deck writer (`crates/warp3d/src/deck.rs`) -> WARP3D 18.5.0 (external solver) -> result parser (`crates/warp3d/src/results.rs`) -> Option 3 FAD evaluator (`crates/warp3d/src/ffs.rs`).

This design defines an ASME V&V 10.1-2012 verification and validation package scoped strictly to the `warp3d/develop` fork (not an upstream `tangency-labs/fieldcraft` pull request). It serves two audiences:
1. **Internal engineering quality gate:** Detects discretization, translation, truncation, and solver-convergence defects on `warp3d/develop` with fail-loud assertions that run within workstation memory and runtime limits.
2. **External technical evidence package:** Supplies a verification and validation record (for external engineering review and peer/Fitness-for-Service audit) using ASME V&V 10.1-2012 terminology that strictly separates code verification (§7.1), calculation verification (§7.2), cross-code parity (non-validation), and physical validation (§8 Approach 1).

WARP3D 18.5.0 is treated as an external black-box executable. The package verifies and validates FieldCraft's mesh generation, input translation, boundary-condition and load mapping, output parsing, and FFS post-processing rather than WARP3D's internal Fortran source code.

## The Problem

Current test coverage on `warp3d/develop` establishes basic translation parity but does not meet ASME V&V 10.1-2012 evidentiary standards for engineering gating or external peer review:

1. **No quantified discretization error:** Existing fracture benchmarks check single meshes against reference numbers without running systematic three-grid refinement studies. They do not measure observed order of accuracy ($p$), Grid Convergence Index (GCI) uncertainty bands, asymptotic-range behavior, or incremental load-step error.
2. **Circular cross-code parity without physical validation:** Existing API TR 579-A tests (`live_api579a_*` in `crates/warp3d/tests/fracture_benchmarks.rs`) compare FieldCraft + WARP3D against FEACrack + WARP3D. Because both pipelines use the same solver and contain no laboratory test measurements, agreement confirms translation parity only and cannot serve as physical validation.
3. **Production crack mesher blocks uniform 3D refinement:** `crates/mesh/src/crack/` currently hardcodes outer block element counts, leaves the outer square transition ring (`[0.792 * r_box, r_box]`) unrefined at a single element layer, and uses constant first-step 1D grading that changes the underlying coordinate stretching curve when element counts change. As a result, scaling existing user parameters fails to maintain geometric similarity, drops effective refinement ratios below $r = 1.3$, and shifts physical domain-integral ring boundaries between grids.
4. **Silent solver and parser blind spots:** Under existing tooling, `runner.rs` truncates `stdout_log` to the trailing 40 lines / 4 KiB while `deck.rs` emits `adaptive on` and `results.rs` hardcodes `converged: true, cutback: None`, hiding early Newton non-convergence or adaptive step cutbacks that invalidate temporal convergence ratios. Similarly, `MAX_DOMAINS = 4_096` and `MAX_FRAME_VALUES = 30_000_000` can truncate outputs silently, default `1.0e-3` force tolerances can pollute fine Hex20 differences, and parallel `cargo test -- --ignored` invocations can launch concurrent multi-threaded PARDISO solvers that exceed the workstation's 7.7 GB WSL 2 memory limit.
5. **Documentation drift:** `docs/warp3d.md` prescribes tight crack tubes ($r \le 0.05a$, Rings 2–5), contradicting `crates/warp3d/src/ffs.rs` (which warns against tight inner rings and selects outer plateau rings), and cites `crack_tip_coincident` where the mesher emits `crack_tip_tied`.

**Proposed solution:** Introduce a rebase-isolated five-layer V&V package (`Tier 0` offline math verification, `Tier 1` Sneddon analytical code verification, `Tier 2` `PlateSurface` spatial and load-step calculation verification, `Tier 3` explicitly classified cross-code parity, and `Tier 4` two-part strict §8 Approach 1 physical validation on scalar pre-tearing CMOD). Refactor `crates/mesh/src/crack/` internally so one shared 3D block builder supports both bit-for-bit unchanged production defaults and uniform $k \in \{2, 3, 4\}$ 3D h-refinement over fixed smooth stretching maps, add bounded streaming cutback/non-convergence counters in fork-only `crates/warp3d/src/runner.rs`, extract shared test helpers into `crates/warp3d/tests/common/mod.rs`, house the V&V suite in a dedicated integration-test binary (`crates/warp3d/tests/vv10/main.rs`), and publish an ASME V&V 10.1-2012 plan and evidence register in `docs/warp3d_vv10_plan.md`.

## Goals

*   **Conflict-Free Rebase Isolation:** Modify zero lines in all upstream `tangency-labs/fieldcraft` crates and files (listed in Technical Plan §1), `Cargo.toml`, `Cargo.lock`, `CrackParams`, and `crates/warp3d/src/ffs.rs`. Add zero new Cargo dependencies.
*   **Single-Builder Uniform 3D Refinement with Preserved Legacy Output:** Preserve bit-for-bit identical output from `generate_crack_mesh(&params)` on legacy inputs while exposing a fork-only library entry point inside `crates/mesh/src/crack/` that executes the same 3D block builder with uniform $k \in \{2, 3, 4\}$ scaling ($r_{32} = 1.500$, $r_{21} = 1.333$), fixed smooth coordinate stretching maps, and returned physical `ring_outer_radii` so all three grids share exact physical domain-integral ring boundaries.
*   **Verified Zero-Dependency V&V Math (Tier 0, Offline CI):** Implement pure-Rust `ThreeGridGci` (strictly monotone bracketed bisection with typed fail-loud diagnostics and zero silent 2-grid fallback) reproducing ASME V&V 10.1-2012 Table 2 ($p = 2.00256154$, $\text{GCI} = 0.00128381$), and an exact closed-form normal CDF area metric (Abramowitz–Stegun 7.1.26 `erf`, zero Simpson quadrature) reproducing ASME V&V 10.1-2012 §8.3 ($M = 5.3\%$) and analytical identities to $\le 10^{-5}$.
*   **Analytical Code Verification (Tier 1):** Run a standalone uniform 3-grid Sneddon pressurized penny-crack study (`Hex8`/`Wedge6`, `K_J`, $R/a = H/a = 40$ with verified $R/a = 30$ vs $40$ finite-domain truncation bias $< 0.02\%$) that enforces strict monotone 3-grid convergence with finite-domain $\text{GCI}_{21} \le 1.0\%$ and separates finite-domain GCI from infinite-body analytical agreement ($|K_{\text{extrap}} - K_{\text{Sneddon}}| / K_{\text{Sneddon}} \le 0.5\%$).
*   **Workstation-Bounded Calculation Verification (Tier 2):** Run serialized live WARP3D 18.5.0 studies on `PlateSurface` ($8t \times 8t$) within $\le 5\text{ GB}$ peak RAM, $\le 20\text{ min}$ total wall clock, and $\le 10\text{ min}$ for the finest Grid 1 EPFM solve:
    *   Strictly monotone spatial 3-grid GCI on deepest-point ($\phi = 90^\circ$) linear-elastic $K_J$ with $\text{GCI}_{21} \le 1.0\%$.
    *   Spatial 3-grid GCI on deepest-point EPFM $J$ at exact nominal applied stress $\sigma_m / \sigma_{YS} = 1.00$ with tightened Newton force tolerance $1.0 \times 10^{-6}$ and $\text{GCI}_{21} \le 1.0\%$ (permitting `NoiseFloorDominated` only when the Grid 2 `10^{-6}` vs `10^{-4}` convergence-floor check passes and total 3-grid spread is $\le 0.5\%$, without fabricating $p$ or falling back to 2-grid extrapolation).
    *   Radial-width-weighted $\bar{J}$ over the exact shared physical annulus $[r(1/3), r(1.00)]$ (`n_rings = 3k` -> `Rings 3..=6`, `4..=9`, `5..=12`), shadow-audited through unmodified `crates/warp3d/src/ffs.rs` (`RingExclusion::Count` and `RingExclusion::Auto`, which automatically selects the widest outer plateau suffix for $\ge 7$ rings within $< 1.5\text{–}2\%$ spread; the diagnostic shadow-audit delta reports the difference between physical-annulus $\bar{J}$ and `Auto` selection).
    *   Medium-grid load-step convergence study ($25 / 50 / 100$ steps at `increment_interval = 1 / 2 / 4`) on EPFM $J(\sigma_m / \sigma_{YS} = 1.00)$ with temporal $\text{GCI}_t \le 1.0\%$, reporting downstream sensitivity on Option 3 allowable toughness ratio $K_{r,\text{allow}}$ and `reserve_factor` via `ffs.rs`.
    *   Fail-loud runtime assertions on zero adaptive cutbacks, zero Newton non-convergence notices (via fork-only `runner.rs` streaming counters), `!sol.domains_truncated`, complete step numbering, global load-reaction equilibrium, and binary/runtime provenance logging.
*   **Explicit Cross-Code Classification (Tier 3):** Keep existing `live_api579a_*` benchmarks in `crates/warp3d/tests/fracture_benchmarks.rs` and document them in `docs/warp3d_vv10_plan.md` strictly as FEACrack + WARP3D translation parity (non-validation), including the $8t \times 8t$ vs $16t \times 16t$ domain distinction.
*   **Two-Part Physical Validation (Tier 4, Strict §8 Approach 1):**
    *   *Part A (immediate with Tiers 0–3):* Publish `docs/warp3d_vv10_plan.md` pre-registering the strict Approach 1 protocol ($\Delta = 3\sigma$, normalized area metric $M \le 10\%$ on scalar pre-tearing CMOD at `Force = 240.3 kN`) explicitly marked `PENDING PART B DATA — NOT YET VALIDATED`, ship only data-agnostic utilities (closed-form area metric, engineering-to-engineering-plastic converter `eng_to_eng_plastic`, CMOD extractor with `2 * |R_y|` quarter-symmetry equilibrium), and reconcile stale claims in `docs/warp3d.md`.
    *   *Part B (unblocked follow-up):* Transcribe verbatim Appendix A geometry, 17-point Lab-1 constitutive curve, uniform remote traction, `nlgeom = false` + `eng_to_eng_plastic`, `y_gauge = 0.0`, and measured pre-tearing CMOD (`0.10312 mm` at `240.3 kN`) from **NASA/TM-2012-217456** (Phase I Results, March 2012, Wells & Allen, pp. 71–74) with exact table/page citations, run a fast linear-elastic `k = 3` vs `k = 4` CMOD discretization check, execute live `Grid 2` (`k = 3`) EPFM validation (with conditional `k = 4` EPFM check if $M > 7\%$), verify `2 * |R_y|` within `1e-4`, and verify $M \le 10\%$.

## Non-Goals

*   Modifying any upstream `tangency-labs/fieldcraft` file (listed in Technical Plan §1), `Cargo.toml`, `Cargo.lock`, `CrackParams`, `crates/warp3d/src/ffs.rs`, or `crates/warp3d/src/results.rs` (PR-scope boundary).
*   Verifying or modifying WARP3D 18.5.0's internal Fortran source code.
*   Running ASME V&V 10.1 §9 Approach 2 input-uncertainty propagation (Monte Carlo or Latin Hypercube sampling) or mixing Approach 1 SME intervals with Approach 2 intervals.
*   Modeling ductile tearing, stable crack growth, or maximum/burst load ($P_c$) in Tier 4 (including the `251.8–252.0 kN` tearing-initiation point where `0.5 mm` local crack extension occurred at $\phi = 17^\circ$).
*   Mixing small-strain kinematics (`nlgeom = false`) with true stress-strain inputs (explicitly flagged as incompatible in NASA/TM-2012-217456 §4.3.5, p. 47).
*   Treating API TR 579-A cross-code parity (Tier 3) as physical validation.
*   Running spatial 3-grid GCI directly on curve-fitted API TR 579-A $H$ or silently falling back to 2-grid Richardson extrapolation on oscillatory, divergent, or $r \le 1.3$ grid triplets.
*   Shipping specimen-specific NASA structs or dummy passing validation tests in Part A commits prior to Part B (`tier4_validation.rs`).

## Resolved Decisions

*   **Part B NASA Specimen Selection:** Selected **NASA/TM-2012-217456** (*Analytical Round Robin for Elastic-Plastic Analysis of Surface Cracked Plates: Phase I Results*, D.N. Wells & P.A. Allen, March 2012; 2219-T8 aluminum SCT plate, Appendix A pp. 71–74). Phase II (**NASA/TM-2017-218233**) was dropped because its PDF omits tabular stress-strain and Force-CMOD data (which were distributed in an external zip archive). This locks all Part B modeling choices:
    *   **Quarter-symmetry `PlateSurface` mapping (`CrackParams`):** `t = 0.00950 m` ($B = 9.50\text{ mm}$), `width = Some(0.04441)` m (half-width $W/2 = 88.82/2\text{ mm}$), `height = Some(0.08890)` m (half-height $L/2 = 203.2 - 114.3 = 88.9\text{ mm}$), `a = 0.00617 m`, `c = Some(0.00635)` m ($2c = 12.70\text{ mm}$).
    *   **BCs, equilibrium, and gauge offset:** Uniform remote traction `Load::Pressure` on `load_end` (all 4 WARP3D labs, Table 3 p. 31), full-plate axial equilibrium $F_{\text{full}} = 2 |R_y|$ (quarter symmetry spans half-width $W/2$ and full thickness $B$), and ring gauge at crack mouth `y_gauge = 0.0` ($\text{CMOD} = 2 u_y(0, 0, 0)$).
    *   **Kinematics & constitutive pair:** `nlgeom = false` paired with engineering plastic strain (`eng_to_eng_plastic`) on the verbatim 17-point Lab-1 WARP3D engineering table (Table A2, p. 74; $E = 74.46\text{ GPa}$, $\nu = 0.33$), matching NASA §6 Recommended Practices and avoiding §4.3.5 incompatibility.
    *   **Locked scalar SRQ:** Strictly pre-tearing CMOD at `Force = 240.3 kN` (`CMOD_exp = 0.10312 mm`, Table A2 p. 74).

## Critical User Journeys (CUJs)

### CUJ 1: Fast Offline CI Gate (Tier 0 Verification & Legacy Mesher Protection)

*   **Given:** A developer or CI runner checks out `warp3d/develop` without a WARP3D 18.5.0 binary installed.
*   **When:** They run `cargo test -p fieldcraft-mesh --lib` and `cargo test -p fieldcraft-warp3d --test vv10` (default non-ignored tests).
*   **Then:**
    *   `generate_crack_mesh(&params)` passes bit-for-bit regression checks against the pre-refactor legacy mesh snapshot.
    *   Uniform 3D mesh preflight checks verify exact $k^3$ element scaling ($r_{32} = 1.500$, $r_{21} = 1.333$), shared physical ring boundaries, positive Jacobians, and guaranteed unconstrained corner node `[0, 0, 0]`.
    *   `ThreeGridGci`, closed-form normal CDF area metric, engineering-to-engineering-plastic strain conversion (`eng_to_eng_plastic`), and CMOD extraction pass all deterministic unit and ASME V&V 10.1-2012 reference checks within a target `< 5 s` budget.

### CUJ 2: Workstation Live Code & Calculation Verification (Tiers 1 & 2 Quality Gate)

*   **Given:** A workstation running WSL 2 (7.7 GB RAM limit) with WARP3D 18.5.0 configured and `FIELDCRAFT_REQUIRE_WARP3D=1` set.
*   **When:** The engineer executes `cargo test -p fieldcraft-warp3d --test vv10 -- --ignored --nocapture` (optionally setting `FIELDCRAFT_VV_ARTIFACTS_DIR` to retain generated `.inp` decks).
*   **Then:**
    *   A process-global mutex serializes all live WARP3D solves so peak RAM stays $\le 5\text{ GB}$ and total runtime stays $\le 20\text{ min}$ (finest Grid 1 EPFM solve $\le 10\text{ min}$).
    *   Each solve logs a standardized provenance header (binary path/source, thread count, element/node/equation counts, peak RSS, elapsed time, cutback/non-convergence counts) and hard-asserts zero cutbacks, zero Newton failures, `!sol.domains_truncated`, complete step numbering, and load-reaction equilibrium.
    *   Tier 1 (Sneddon) and Tier 2 elastic $K_J$ pass strict monotone 3-grid GCI; Tier 2 EPFM $J(\sigma_m / \sigma_{YS} = 1.00)$ passes spatial GCI (or verified `NoiseFloorDominated` with $\le 0.5\%$ spread) and medium-grid `25 / 50 / 100` load-step convergence, printing per-ring diagnostics and the `ffs.rs` `RingExclusion::Auto` shadow-audit delta.

### CUJ 3: External Peer / FFS Engineering Evidence Review

*   **Given:** An external fracture or FFS reviewer inspects `docs/warp3d.md` and follows the link to `docs/warp3d_vv10_plan.md`.
*   **When:** They audit the V&V claim structure, recorded numerical evidence, and limitations.
*   **Then:**
    *   `docs/warp3d.md` is consistent with `crates/warp3d/src/ffs.rs` and `templates.rs` (`crack_tip_tied`, outer plateau rings).
    *   `docs/warp3d_vv10_plan.md` provides a glossary, Model Hierarchy, PIRT/SRQ register, uncertainty ledger, defect-isolation matrix, geometry split table ($8t \times 8t$ Tier 2 vs $16t \times 16t$ Tier 3), recorded Tier 0–3 results, explicit classification of Tier 3 as non-validation cross-code parity, and the pre-registered Tier 4 NASA/TM-2012-217456 protocol clearly labeled `PENDING PART B DATA — NOT YET VALIDATED` until Part B executes.

### CUJ 4: Part B Physical Validation Execution (NASA/TM-2012-217456 Appendix A)

*   **Given:** Part A is merged on `warp3d/develop` and the NASA/TM-2012-217456 Appendix A (pp. 71–74) specification is locked.
*   **When:** The verbatim geometry, 17-point Lab-1 constitutive curve, uniform traction load (`240.3 kN`), `nlgeom = false` + `eng_to_eng_plastic`, `y_gauge = 0.0`, and measured pre-tearing CMOD (`0.10312 mm`) are implemented in `crates/warp3d/tests/vv10/tier4_validation.rs` and the live Tier 4 test is executed.
*   **Then:**
    *   A fast linear-elastic `k = 3` vs `k = 4` CMOD check bounds elastic discretization sensitivity on the NASA geometry.
    *   The test converts the 17-point engineering table via `eng_to_eng_plastic`, runs Grid 2 (`k = 3`, `3,618` Hex20) with `nlgeom = false` and `nl.tolerances.force = 1.0e-6`, extracts scalar pre-tearing CMOD at `[0, 0, 0]`, verifies full-plate reaction `2 * |R_y|` matches `240.3 kN` within `1e-4`, computes the closed-form Approach 1 area metric using pre-registered $\Delta = 3\sigma$ intervals ($\Delta^{\text{exp}} = 3.0\%$, $\Delta^{\text{mod}} = 4.5\%$), asserts $M \le 10\%$ (triggering a conditional `k = 4` EPFM verification check if $M > 7\%$), and updates `docs/warp3d_vv10_plan.md` from `PENDING PART B DATA` to `VALIDATED` with exact NASA/TM-2012-217456 table/page citations.

## Technical Plan (Architecture)

### 1. System Boundary & Data Flow

Upstream `tangency-labs/fieldcraft` crates and files (`crates/model`, `crates/decks`, `crates/solver`, `crates/io`, `crates/engine`, `crates/ui-egui`, non-crack `crates/mesh`, `tests/oracle/`, `docs/verification.md`), `Cargo.toml`, `Cargo.lock`, and `CrackParams` remain at zero lines modified for rebase isolation. Within fork-only `crates/warp3d`, `src/{lib.rs,deck.rs,results.rs,ffs.rs,fracture.rs}` also remain unmodified as a deliberate PR-scope boundary (with follow-up work tracked to wire cutback/convergence state into `Warp3dSolution`), while shared test helpers move into `crates/warp3d/tests/common/mod.rs` for both `fracture_benchmarks.rs` and `vv10/main.rs`.

```text
+------------------------------------------------------------------------------+
|                         FORK-ONLY V&V PACKAGE BOUNDARY                       |
|                                                                              |
|  crates/mesh/src/crack/ (MODIFIED)                                           |
|    generate_crack_mesh(&CrackParams) --------> legacy profile        --+      |
|    generate_uniform_crack_mesh(&p, level) ---> uniform profile       --+      |
|                                                                       v      |
|                                              Single build_surface_domain()   |
|                                              + validity_gate_elements()      |
|                                              -> UniformCrackMesh {           |
|                                                   mesh, ring_outer_radii, k  |
|                                                 }                            |
|                                                       |                      |
|  crates/warp3d/src/ (ONLY runner.rs MODIFIED)         v                      |
|    deck.rs (0 lines) -> .inp deck -> runner.rs::run_warp3d_with_telemetry()  |
|                                         |  * stream_stdout/stderr classifier |
|                                         |  * Linux /proc/<pid>/status VmHWM  |
|                                         v                                    |
|                                 WARP3D 18.5.0 (external black-box binary)    |
|                                         |                                    |
|    results.rs (0 lines) <- flat files + preparsed domains                    |
|          |                                                                   |
|          +---> (Warp3dSolution, Warp3dRunTelemetry)                          |
|          |                                                                   |
|          +---> ffs.rs (0 lines): shadow audit via RingExclusion::Count & Auto|
|                                                                              |
|  crates/warp3d/tests/                                                        |
|    common/mod.rs (NEW shared builders/materials/threads)                     |
|    fracture_benchmarks.rs (imports common::*)                                |
|    vv10/ (NEW BINARY)                                                        |
|      main.rs -> gci.rs | stats.rs | harness.rs (Mutex<()> lock + assertions) |
|              -> tier0_offline.rs | tier1_sneddon.rs | tier2_plate_surface.rs |
|              -> [Part B] tier4_validation.rs                                 |
|                                                                              |
|  docs/                                                                       |
|    warp3d.md (reconciled + linked) ---> warp3d_vv10_plan.md (NEW V&V Plan)   |
+------------------------------------------------------------------------------+
```

### 2. Single-Builder Uniform 3D Crack Mesher (`crates/mesh/src/crack/`)

To verify the actual production `Hex20` mesher without duplicating 3D topology logic or changing `CrackParams`, `build_surface_domain` (`crates/mesh/src/crack/templates.rs`) is parameterized over an internal grid-profile strategy supporting both legacy counts/grading and uniform 3D refinement:

#### Legacy Path
*   `generate_crack_mesh(params)` supplies the exact existing block counts, `ring_radii()` (preserving `BENCHMARK_RING_RATIOS` at `n_rings == 6, ring_grading == 1.8`), and existing `graded_1d` calls.
*   Output node coordinates, element connectivity, and set membership remain bit-for-bit identical to pre-refactor output, enforced by a deterministic hash/equality regression test in `crates/mesh`.

#### Uniform Path & Dedicated Entry Point
*   Fork-only public library API in `crates/mesh/src/crack/mod.rs` (zero edits to `CrackParams` or `crates/engine/src/cmd/crack.rs`):

```rust
pub struct UniformCrackMesh {
    pub mesh: CrackMesh,
    /// Outer physical radius (SI metres) of each polar ring 1..=n_rings inside 0.792 * R_box.
    pub ring_outer_radii: Vec<f64>,
    /// Integer refinement multiplier k >= 2 (e.g., 2, 3, 4).
    pub refinement_level: usize,
}

pub fn generate_uniform_crack_mesh(
    params: &CrackParams,
    level: usize,
) -> Result<UniformCrackMesh>
```

*   **Validation & Scope:** Rejects `level < 2` or templates other than `CrackTemplate::PlateSurface` with `Error::Invalid(...)`, validates geometric bounds (`a`, `c`, `t`, `width`, `height`, `tube_radius_ratio`, `phi_clustering`) through shared validation logic, derives all block counts strictly from `level = k` so callers cannot pass mismatched counts, and enforces `max_crack_elements()` before allocating buffers.
*   **Exact Macro-Topology (`n_rings = 3k`, `k in {2, 3, 4}`):**
    *   Polar rings `3k` (`6, 9, 12`), outer transition layers `k` (`2, 3, 4`), circumferential crack-tube sectors `4k` (`8, 12, 16`), crack-front angle divisions `4k` (`8, 12, 16`), radial/blend/ligament/far block counts `k`, and top extrusion layers `2k` (`4, 6, 8`).
    *   Every count fits within existing `CrackParams` bounds (`3..=12`, `4..=16`, `8..=40`).
    *   Exact total `Hex20` element count is $E(k) = 134 k^3$ (summing the 6 topological macro-blocks scaled uniformly by $k$ along each axis):
        *   Grid 3 ($k = 2$): `1,072` Hex20 (~5.2k nodes, ~15.5k DOFs)
        *   Grid 2 ($k = 3$): `3,618` Hex20 (~16.5k nodes, ~49.5k DOFs)
        *   Grid 1 ($k = 4$): `8,576` Hex20 (~38.5k nodes, ~115k DOFs; `+21.8%` above the `7,040` Hex20 run already recorded in `docs/warp3d.md:142`)
    *   Exact global and local edge refinement ratios: $r_{32} = 3/2 = 1.500$, $r_{21} = 4/3 = 1.333$ (both $> 1.3$, $8\times$ total element growth).
*   **Fixed Smooth Analytic Stretching Maps ($u_i = i / N$):** Every graded block uses a resolution-independent deterministic smooth map $s(u) = \alpha u + (1 - \alpha) u^\gamma$ with strictly positive $s'(0) = \alpha > 0$ so inner elements scale strictly as $O(1/k)$ without tip-sliver collapse. Element midside nodes stay at linear chord midpoints (except Ring 1 `mid_frac`) to prevent curved-edge Jacobian distortion:
    *   Polar rings ($r \in [0, 0.792\,R_{\text{box}}]$, $N = 3k$): $r(u) = 0.792\,R_{\text{box}}(0.20\,u + 0.80\,u^{2.2})$.
    *   Outer square transition ($[0.792\,R_{\text{box}}, \text{outer\_square}]$, $N = k$): uniform linear subdivision replacing the single frozen outer layer at `templates.rs:565-575`.
    *   Safe-blend shell ($[R_{\text{box}}, \xi_{\text{out}}]$, $N = k$): linear $s(u) = u$.
    *   Ligament blocks ($[0, 1]$, $N = k$): $s(u) = 0.45\,u + 0.55\,u^{1.6}$.
    *   Far block ($[u_{\text{box}}, \text{width}]$, $N = k$): $s(u) = 0.35\,u + 0.65\,u^{1.8}$.
    *   Top extrusion ($[0, 1]$, $N = 2k$): $s(u) = 0.25\,u + 0.75\,u^{2.0}$.
    *   Crack-front angle ($\phi \in [0, \pi/2]$, $N = 4k$): reuses existing fixed `phi_knot(u, phi_clustering)` (`tube.rs:13-15`).
*   **Shared Physical Ring Boundaries:** Under `n_rings = 3k`, parametric knot $u = 1/3$ falls on the outer boundary of Ring $k$ ($r(1/3) = 0.1093\,R_{\text{box}}$) and $u = 1.00$ falls on Ring $3k$ ($0.792\,R_{\text{box}}$) on all three grids. Thus WARP3D Rings `3..=6` (4 rings on Grid 3), `4..=9` (6 rings on Grid 2), and `5..=12` (8 rings on Grid 1) span the exact same physical annulus $[r(1/3), r(1.00)]$ strictly inside $R_{\text{box}}$.

### 3. Fork-Only Subprocess Telemetry (`crates/warp3d/src/runner.rs`)

Following the runner-only telemetry design (`crates/warp3d/src/{lib.rs,deck.rs,results.rs,ffs.rs}` remain untouched as a PR-scope boundary), `runner.rs` exposes internal-use `#[doc(hidden)] pub` telemetry hooks:

```rust
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Warp3dRunTelemetry {
    pub adaptive_cutbacks: usize,
    pub non_convergence_notices: usize,
    pub total_stdout_lines: usize,
    pub elapsed_secs: f64,
    /// High-water mark RSS (KiB) of the child process on Linux/WSL2 via `/proc/<pid>/status` (`VmHWM`).
    pub peak_rss_kib: Option<u64>,
    /// Up to 8 bounded sample lines (`<= 256` bytes each) that triggered cutback/non-convergence counts.
    pub sample_notices: Vec<String>,
}

#[doc(hidden)]
pub fn run_warp3d_with_telemetry(
    model: &Model,
    step: &str,
    crack: Option<&CrackFrontSpec>,
    threads: usize,
    deck_path: Option<&Path>,
    cancel: &AtomicBool,
    bin_override: Option<&Path>,
) -> Result<(Warp3dSolution, Warp3dRunTelemetry)>
```

*   **Streaming Stdout/Stderr Classifier:** Tracks `seen_loading_step` before counting events, preventing false positives on WARP3D's echoed input deck banners (`adaptive on`, `adaptive solution on`, `divergence check on`, `nonconvergent solutions`). Pattern matching across `stdout` (and `stderr` if a forced-cutback calibration run against WARP3D 18.5.0 emits notices there) classifies adaptive cutback and Newton non-convergence notices, capturing bounded sample lines for immediate failure diagnostics.
*   **Safe Peak-RSS Sampling (`#[cfg(target_os = "linux")]`):** Inside the existing poll loop in `run_warp3d_inner` (sampled before checking child exit), reads `/proc/<pid>/status` via safe `std::fs::read_to_string` (`#![forbid(unsafe_code)]` preserved) and keeps the running maximum `VmHWM` KiB. Returns `None` on non-Linux targets or if the process exits before the first sample.
*   **Backward Compatibility & Wasm Safety:** Existing `run_warp3d` and `run_warp3d_with_override` call `run_warp3d_inner` and drop the telemetry tuple element. `#[cfg(target_arch = "wasm32")]` provides a matching stub returning `Warp3dError::Unsupported`.

### 4. Dedicated V&V Test Suite & Mathematical Contracts (`crates/warp3d/tests/vv10/` + `common/mod.rs`)

Shared model/material/thread helpers (`api579a_steel_material`, `crack_mesh_to_model`, `sneddon_penny_ki`, `bench_threads`) live in `crates/warp3d/tests/common/mod.rs` and are imported by both `fracture_benchmarks.rs` and the standalone V&V integration-test binary (`crates/warp3d/tests/vv10/main.rs`):

*   `crates/warp3d/tests/common/mod.rs` — shared test builders, material models, analytical references, and `bench_threads()`.
*   `crates/warp3d/tests/vv10/main.rs` — module wiring and shared constants.
*   `crates/warp3d/tests/vv10/gci.rs` — `ThreeGridGci` (zero-dependency pure Rust).
*   `crates/warp3d/tests/vv10/stats.rs` — closed-form Approach 1 normal CDF area metric, engineering-to-engineering-plastic strain converter (`eng_to_eng_plastic`), and CMOD/reaction extractor.
*   `crates/warp3d/tests/vv10/harness.rs` — process-global `WARP3D_LIVE_LOCK: Mutex<()>`, thread resolution via `common::bench_threads()` (with `<= 2` thread cap option for Grid 1 RAM safety), provenance logging, optional deck artifact retention (`FIELDCRAFT_VV_ARTIFACTS_DIR`), and `assert_clean_run`.
*   `crates/warp3d/tests/vv10/tier0_offline.rs` — default CI tests (no WARP3D binary required).
*   `crates/warp3d/tests/vv10/tier1_sneddon.rs` — `#[ignore]` live Sneddon code verification.
*   `crates/warp3d/tests/vv10/tier2_plate_surface.rs` — `#[ignore]` live `PlateSurface` spatial + load-step calculation verification.
*   *(Part B)* `crates/warp3d/tests/vv10/tier4_validation.rs`.

#### `gci.rs` — Exact Monotone Bisection `ThreeGridGci`
Given fine-to-coarse spacings $h_1 < h_2 < h_3$ and scalar SRQs $(f_1, f_2, f_3)$:
1. Validate finite inputs, $h_1 > 0$, $r_{21} = h_2 / h_1 > 1.3$, $r_{32} = h_3 / h_2 > 1.3$, and non-zero reference magnitude (`NonFinite`, `RatioTooSmall`, `NearZeroReference`).
2. Compute $\epsilon_{21} = f_2 - f_1$ and $\epsilon_{32} = f_3 - f_2$:
   *   Zero differences -> `GciError::ZeroDifference`.
   *   Sign reversal ($\epsilon_{32} \cdot \epsilon_{21} < 0$) -> `GciError::Oscillatory`.
   *   Let $\rho = \epsilon_{32} / \epsilon_{21} > 0$ and $R(p) = r_{21}^p (r_{32}^p - 1) / (r_{21}^p - 1)$. Because $R(p)$ is strictly increasing on $(0, \infty)$ with $\lim_{p \to 0^+} R(p) = \ln(r_{32}) / \ln(r_{21})$ (`1.40942` for $r_{32} = 1.5, r_{21} = 4/3$), a positive observed order $p > 0$ exists if and only if $\rho > \ln(r_{32}) / \ln(r_{21})$. Otherwise return `GciError::Divergent`.
3. Solve $R(p) - \rho = 0$ by bracketed bisection on $(0, p_{\max}]$ with hard cap $p_{\max} = 20.0$, returning `GciError::OrderOutOfBounds` if $R(p_{\max}) < \rho$.
4. Compute Richardson extrapolation $f_{\text{extrap}}$, $\text{GCI}_{21}$ and $\text{GCI}_{32}$ (with safety factor $F_s = 1.25$), error band $f_1 (1 \pm \text{GCI}_{21})$, and asymptotic-range ratio $\text{AR} = \text{GCI}_{32} / (r_{21}^p \cdot \text{GCI}_{21})$.
5. Every `GciError` variant carries `(h, f, r21, r32, eps21, eps32)` diagnostics. No silent 2-grid fallback is permitted anywhere.

#### `stats.rs` — Closed-Form Approach 1 Normal CDF Area Metric & Part A Utilities
*   **Analytical Normal CDF Area Metric (ASME V&V 10.1-2012 §8.3, Eqs. 1, 13–14):**
    *   Models $F_{\text{mod}} = \mathcal{N}(\mu_m, \sigma_m^2)$ with $\mu_m = w^{\text{mod}}, \sigma_m = \Delta^{\text{mod}} / 3$ and $F_{\text{exp}} = \mathcal{N}(\mu_e, \sigma_e^2)$ with $\mu_e = w^{\text{exp}}, \sigma_e = \Delta^{\text{exp}} / 3$.
    *   Uses pure-Rust Abramowitz–Stegun 7.1.26 `erf`, $\Phi(z)$, $\phi(z)$, and the exact antiderivative $\int \Phi(z)\,dz = z\Phi(z) + \phi(z)$.
    *   When $\sigma_m \approx \sigma_e$, reduces analytically to $A = |\mu_m - \mu_e|$; when $\sigma_m \neq \sigma_e$, integrating $|F_{\text{mod}} - F_{\text{exp}}|$ across the single crossing point $z^* = (\mu_m - \mu_e) / (\sigma_e - \sigma_m)$ gives:
        $$A = \left| 2(\sigma_e - \sigma_m)\,\phi(z^*) + (\mu_m - \mu_e)\big(2\Phi(z^*) - 1\big) \right|$$
        and normalized metric $M = A / |w^{\text{exp}}|$.
*   **Engineering Stress-Strain to Plastic-Strain Converter (`eng_to_eng_plastic`):**
    *   Converts small-strain engineering pairs $(\varepsilon_{\text{eng}}, \sigma_{\text{eng}})$ into `(plastic_strain, stress)` `HardeningPoint` entries via $\varepsilon_{p,\text{eng}} = \varepsilon_{\text{eng}} - \sigma_{\text{eng}} / E$, matching NASA/TM-2012-217456 §6 Recommended Practice (4)(c)(ii)–(iii) and compatible with `nlgeom = false`.
    *   Clamps Point 0 to exact `strain = 0.0` within a `1e-5` rounding band so `Plastic::Table` satisfies `crates/model/src/materials.rs:433` (`points[0].strain == 0.0`) and `deck.rs:386-388` (strictly linear-elastic up to Point 1), while rejecting non-finite, non-increasing, or negative plastic strain inputs.
*   **CMOD & Reaction Extractor (`extract_cmod_and_reaction`):**
    *   Finds the guaranteed unconstrained `PlateSurface` crack-mouth corner node `[0, 0, 0]` in `StaticResult::nodes` (`LabelMap` order) to compute $\text{CMOD} = 2 u_y(0, 0, 0)$.
    *   Supports both uniform traction (`Load::Pressure` on `load_end`) and displacement-controlled clamped grips (`BoundaryCondition::Displacement` on `load_end`), verifying quarter-symmetry full-plate axial equilibrium $F_{\text{full}} = 2 |R_y|$ (half-model reaction times 2) within `1e-4` relative error.

### 5. Tier Execution Contracts (Tiers 0–4)

*   **Tier 0 (`tier0_offline.rs`, default CI, target `< 5 s`):**
    *   Reproduces ASME V&V 10.1-2012 Table 2 ($p = 2.00256154$, $\text{GCI} = 0.00128381$, band `(12.9750, 13.0083) mm`) to $\le 10^{-6}$ and verifies all `GciError` rejection paths.
    *   Reproduces ASME V&V 10.1-2012 §8.3 ($M = 5.3\%$), the combined unequal-mean / unequal-variance reference ($\mu_m = 1, \sigma_m = 1, \mu_e = 0, \sigma_e = 2 \implies A = 1.1666309$), and closed-form CDF identities to $\le 10^{-5}$.
    *   Verifies `eng_to_eng_plastic` (using a generic synthetic 5-decimal-rounded engineering curve), `extract_cmod_and_reaction`, `runner.rs` stdout/stderr telemetry line classification (including zero false positives on echoed input banners), `generate_crack_mesh` bit-for-bit legacy snapshot, and `generate_uniform_crack_mesh` (`k = 2, 3, 4`) preflight invariants (`1,072 / 3,618 / 8,576` Hex20, shared physical ring radii, positive Jacobians, unconstrained `[0, 0, 0]` corner node).
*   **Tier 1 (`tier1_sneddon.rs`, `#[ignore]` live):**
    *   Standalone 1/8-symmetry uniform Sneddon pressurized penny-crack builder (`Hex8`/`Wedge6`, `l3disop` — WARP3D 8-node linear isoparametric solid, leaving `build_2d_crack_mesh` in `fracture_benchmarks.rs` untouched), with `a = 0.01 m`, `E = 200 GPa`, `nu = 0.30`, crack-face `pressure = 100 MPa`, $R/a = H/a = 40$ (plus $R/a = 30$ truncation bias check asserting $|K_J(40) - K_J(30)| / K_J(40) < 0.02\%$), and `d_box = 0.35 * a` (half-width of the square crack-tip rosette box in the `(r, y)` meridional plane).
    *   Uses uniform refinement triplet `m in {2, 3, 4}` (`r_32 = 1.500`, `r_21 = 1.333`, `n_rings = 3m` inside `0.46 * d_box`, `n_trans = m`, `n_ang = 4m`, `n_left = 2m`, `n_right = 4m`, `n_top = 4m`, `n_theta = 4m`) over the shared physical radial annulus `[r(1/3), r(1.00)]` corresponding to WARP3D Rings `(m+1)..=3m`.
    *   Uses `K_J` (never `Method-1 II8 K_I`, WARP3D's interaction-integral Mode-I SIF output), enforces strictly monotone finite-domain GCI ($\text{GCI}_{21} \le 1.0\%$, singularity-limited $p_{\text{formal}} \approx 1.0$ for linear elements without quarter-point nodes), and checks $|K_{\text{extrap}} - K_{\text{Sneddon}}| / K_{\text{Sneddon}} \le 0.5\%$.
*   **Tier 2 (`tier2_plate_surface.rs`, `#[ignore]` live, serialized via `WARP3D_LIVE_LOCK`):**
    *   **Shared Specimen:** `PlateSurface` (`t = 0.0254 m`, `a/t = 0.40`, `a/c = 0.25`, `width = 8t`, `height = 8t`, `tube_radius_ratio = 0.15` -> unclamped $R_{\text{box}} = 0.15 a < 0.192 a$ curvature limit, `TipConnectivity::Untied`, `MidsidePosition::Midpoint`, `common::api579a_steel_material` $n = 7$, $\sigma_{YS} = 60\text{ ksi} = 413.685\text{ MPa}$). Physical annulus $[r(1/3), r(1.00)] = [0.0164a, 0.1188a]$ corresponds exactly to WARP3D Rings `3..=6` ($k=2$), `4..=9` ($k=3$), and `5..=12` ($k=4$).
    *   **Physical-Band Extraction & `ffs.rs` Shadow Audit:** All Tier 2 studies (2A, 2B, 2C) explicitly pin `CrackFrontSpec.ring_start = Some(1)` and `CrackFrontSpec.rings = Some(3 * k)` so WARP3D evaluates strictly the $3k$ polar rings inside $0.792\,R_{\text{box}}$ without including transition Ring $3k + 1$. The harness computes radial-width-weighted mean $\bar{J} = \sum J_i \Delta r_i / \sum \Delta r_i$ over Rings $(k+1)..=3k$ (`[r(1/3), r(1.00)]`) using `UniformCrackMesh::ring_outer_radii`, logs `(ring, r_in/a, r_out/a, J, K_J)` and spread, and passes `Warp3dSolution` through unmodified `crates/warp3d/src/ffs.rs` twice — once with `RingExclusion::Count { count: k }` (averaging strictly over Rings $(k+1)..=3k$) and once with `RingExclusion::Auto` — reporting the diagnostic shadow-audit delta on the converged grid.
    *   **Study 2A (Elastic Spatial 3-Grid GCI):** `Procedure::Static` at remote tension `1.0 * sigma_YS = 413.685 MPa`, $k \in \{2, 3, 4\}$, deepest-point ($\phi = 90^\circ$) $K_J$, strict monotone GCI with $\text{GCI}_{21} \le 1.0\%$.
    *   **Study 2B (Medium-Grid Load-Step Study):** Grid 2 ($k = 3$, `3,618` Hex20), `NonlinearStatic` (`nlgeom = false`, `nl.tolerances.force = 1.0e-6`), ramp to $1.25\,\sigma_{YS}$ in `25 / 50 / 100` steps with `increment_interval = 1 / 2 / 4` (WARP3D anchors Step 1 when `increment_interval > 1` per `deck.rs:1071`, producing `25 / 26 / 26` evaluated steps `<< MAX_DOMAINS = 4_096`). Extracts EPFM $\bar{J}(\sigma_m / \sigma_{YS} = 1.00)$ at exact steps `20 / 40 / 80` ($r_t = 2.0$), enforces temporal $\text{GCI}_t \le 1.0\%$, evaluates Option 3 `K_{r,\text{allow}}` (allowable toughness ratio on the FAD) and `reserve_factor` (pinned `K_mat = 100 MPa*sqrt(m)`) sensitivity via unmodified `ffs.rs`, and runs a Grid 2 tolerance check (`1.0e-4` vs `1.0e-6`) confirming iterative error is `<= 0.01 |J_80 - J_40|`.
    *   **Study 2C (EPFM Spatial 3-Grid GCI):** $k \in \{2, 3, 4\}$, `NonlinearStatic` (`nlgeom = false`, `nl.tolerances.force = 1.0e-6`), ramp directly to exact anchor $\sigma_m / \sigma_{YS} = 1.00$ in `N_spatial` steps (`N_spatial` is a hardcoded constant pinned from Study 2B, default `40`, keeping frame values `<= 6M << MAX_FRAME_VALUES = 30M`), with `every_step: None, increment_interval: None` (final increment only -> `17 / 25 / 33` domains `<< 4,096`). Evaluates a Study 2C outcome enum (`MonotoneGci(GciReport)` vs `NoiseFloorDominated`): requires `GCI_21 <= 1.0%`, permitting `NoiseFloorDominated` strictly when `compute_three_grid_gci` returns `Oscillatory | ZeroDifference | Divergent`, total 3-grid relative spread is `<= 0.5%`, and a lazy self-contained Grid 2 convergence-floor check inside Study 2C confirms `|J_2(1e-4) - J_2(1e-6)| / |J_2(1e-6)| <= 1e-3` (never fabricating $p$ or falling back to 2-grid extrapolation).
    *   **Runtime & Resource Guards (`assert_clean_run`):** Hard-asserts `adaptive_cutbacks == 0`, `non_convergence_notices == 0`, `!sol.domains_truncated`, `sol.step_numbers == (1..=planned_steps)`, zero `>>>`/`>>>>>` WARP3D solver warning/error prefixes in `sol.warnings`, global force-reaction equilibrium `||applied_total + reaction_total||_2 / ||applied_total||_2.max(1e-12) <= 1e-4`, `StaticResult` step load-factor parity against the planned ramp, and `peak_rss_kib <= 5 * 1024 * 1024` on Linux/WSL2.
*   **Tier 3 (Cross-Code Parity — Unmodified Benchmarks):** Existing `live_api579a_*` benchmarks stay in `crates/warp3d/tests/fracture_benchmarks.rs` (importing `common::*`) and are classified in `docs/warp3d_vv10_plan.md` strictly as FEACrack + WARP3D translation parity (documenting the $8t \times 8t$ vs $16t \times 16t$ domain split).
*   **Tier 4 (Physical Validation — Two-Part Delivery, NASA/TM-2012-217456):**
    *   *Part A:* Ships zero specimen-specific structs or validation tests and marks Tier 4 `PENDING PART B DATA — NOT YET VALIDATED` in `docs/warp3d_vv10_plan.md`.
    *   *Part B (unblocked follow-up):* Exercises `mesh.crack` (`PlateSurface` via `generate_uniform_crack_mesh(&params, 3)`, `3,618` Hex20) against **NASA/TM-2012-217456** (2219-T8 aluminum SCT plate, Appendix A pp. 71–74), plus a fast linear-elastic `k = 3` vs `k = 4` CMOD discretization check (and conditional `k = 4` EPFM check if $M > 7\%$):
        *   **Quarter-symmetry geometry:** `t = 0.00950 m` ($B = 9.50\text{ mm}$), `width = Some(0.04441)` m ($W/2 = 44.41\text{ mm}$), `height = Some(0.08890)` m ($L/2 = 88.9\text{ mm}$), `a = 0.00617 m`, `c = Some(0.00635)` m ($2c = 12.70\text{ mm}$), `tube_radius_ratio = 0.15`, `TipConnectivity::Untied`, `MidsidePosition::Midpoint`.
        *   **BCs & kinematics:** Uniform remote traction `Load::Pressure` on `load_end` ($\sigma_{\text{remote}} = F_{\text{full}} / (0.08882 \times 0.00950)$), `y_gauge = 0.0` ($\text{CMOD} = 2 u_y(0, 0, 0)$), `nlgeom = false` paired with `eng_to_eng_plastic` (`E = 74.46 GPa`, `nu = 0.33`, 17-point Lab-1 WARP3D engineering table from Table A2 p. 74), `40` uniform `NonlinearStatic` steps (`nl.tolerances.force = 1.0e-6`) from `0` to `240.3 kN`.
        *   **Pre-registered scalar SRQ & Approach 1 gate:** Strictly pre-tearing CMOD at `Force = 240.3 kN` (`CMOD_exp = 0.10312 mm`, Table A2 p. 74), $\Delta^{\text{exp}} = 3.0\% \times w^{\text{exp}}$ (clip-gauge measurement and specimen tolerance allowance) and $\Delta^{\text{mod}} = 4.5\% \times w^{\text{mod}}$ (constitutive/discretization/idealization SME allowance), asserting `M <= 10%` (standardized §8.3 acceptance threshold) and $|2 |R_y| - F_{\text{full}}| / F_{\text{full}} \le 10^{-4}$. (Reports non-gating diagnostics for §4.1 `30–150 kN` elastic stiffness vs `2,676 kN/mm ± 2.5%` and the `252.0 kN` tearing-initiation reference `0.11354 mm` / Lab-1 `0.1066 mm`.)

### 6. Documentation Architecture (`docs/warp3d.md` & `docs/warp3d_vv10_plan.md`)

*   **Reconcile `docs/warp3d.md`:** Update line 141 to remove the stale tight-tube ($r \le 0.05a$, Rings 2–5) prescription that contradicts `crates/warp3d/src/ffs.rs:77-95`, correct `crack_tip_coincident` -> `crack_tip_tied` on line 149 (`templates.rs:845`), and add a section linking to `docs/warp3d_vv10_plan.md`.
*   **Author `docs/warp3d_vv10_plan.md`:** Structured directly around ASME V&V 10.1-2012 with: (1) Glossary & Nomenclature, (2) Model Hierarchy & Pipeline Scope, (3) PIRT & SRQ Register, (4) Uncertainty Ledger & Tolerance Floor, (5) Defect-Isolation Matrix, (6) Geometry & Parameter Split Table ($8t \times 8t$ Tier 2 vs $16t \times 16t$ Tier 3), (7) Recorded Tier 0–3 Verification & Parity Results (including runtime, peak RSS, $p$, $\text{GCI}_{21}$, ring spreads, and `ffs.rs` shadow-audit deltas), and (8) Pre-Registered Tier 4 Approach 1 Protocol explicitly marked `PENDING PART B DATA — NOT YET VALIDATED`.

## Alternatives Considered

### Alternative A: Spatial 3-Grid GCI Directly on API TR 579-A Curve-Fitted `H`

*   **Pros:** Reuses the existing `fit_api579a_eq18` headline scalar directly and needs no separate fixed-load SRQ extraction.
*   **Cons:** Confounds spatial discretization error, incremental load-step error, contained-yielding radial ring drift, and coarse grid-search discretization noise from `fit_api579a_eq18` inside a single nonlinear fit parameter.
*   **Reason for Rejection:** Spatial GCI must isolate discretization error on direct solver SRQs ($K_J$ and EPFM $J$ at fixed $\sigma_m / \sigma_{YS} = 1.00$), with Option 3 $K_{r,\text{allow}}$ and `reserve_factor` reported as downstream sensitivities in the load-step study.

### Alternative B: Zero-Line Mesher Scaling via Existing `CrackParams`, or Adding a Refinement Field to `CrackParams` + Editing `crates/engine`

*   **Pros:** Scaling only `(n_rings, n_sectors, n_phi)` keeps `crates/mesh/src/crack/` at zero lines; adding a field to `CrackParams` exposes uniform refinement through CLI/UI commands.
*   **Cons:** Scaling only `(n_rings, n_sectors, n_phi)` with constant `ring_grading = 1.30` leaves `n_blend`, `n_lig`, `n_far`, `n_top`, `n_rad`, and the outer transition layer frozen, drops effective $r_{32}$ to `1.244 < 1.3`, crushes Ring 1 exponentially, and shifts physical domain-integral ring radii across grids. Conversely, adding a field to `CrackParams` breaks struct literals in `crates/engine/src/cmd/crack.rs:149-168`, expanding the rebase surface into upstream `crates/engine` for a V&V-only knob that everyday users do not need.
*   **Reason for Rejection:** `crates/mesh/src/crack/` is fork-only, so a dedicated library entry point (`generate_uniform_crack_mesh`) achieves exact 3D uniform refinement while keeping `CrackParams` and `crates/engine` at zero lines modified.

### Alternative C: Separate Duplicated V&V-Only Mesher Inside `crates/mesh/src/crack/`

*   **Pros:** Leaves `build_surface_domain` completely untouched and avoids designing an internal grid-profile strategy.
*   **Cons:** Duplicates 3D `PlateSurface` mapping, `TipRegistry`, `hex20_from_3x3x3` connectivity, and set tagging across two code paths, creating permanent maintenance drift and invalidating the V&V claim that Tier 2 verifies the production `mesh.crack` builder.
*   **Reason for Rejection:** Extracting a shared grid-profile strategy into `build_surface_domain` enables deterministic regression testing of legacy output while sharing the `PlateSurface` 3D block-topology and connectivity builder (`build_surface_domain`).

### Alternative D: Integer `1 : 2 : 3` 3D Scaling or `n_rings = 2k` (`4, 6, 8`) Radial Layout for Tier 2

*   **Pros:** Integer `1 : 2 : 3` scaling is conceptually simple (`r32 = 2.0, r21 = 1.5`); `n_rings = 2k` (`944 -> 3,186 -> 7,552` Hex20) saves ~12% elements on Grid 1 relative to `3k`.
*   **Cons:** `1 : 2 : 3` multiplies 3D element counts by $27\times$, either exceeding the `<= 5 GB` WSL 2 RAM cap on Grid 1 (`> 11,500` Hex20) or forcing Grid 3 below ~400 Hex20 outside the asymptotic range. With `n_rings = 2k`, Grid 3 (`k = 2`) has only 2 rings in the shared physical annulus `[r(0.50), r(1.00)]`, weakening ring-spread and `RingExclusion::Auto` shadow-audit diagnostics compared with 4 rings under `n_rings = 3k` (`6, 9, 12`, `1,072 -> 3,618 -> 8,576` Hex20).
*   **Reason for Rejection:** `1 : 2 : 3` violates the `27x` RAM/asymptotic-range constraint; `n_rings = 3k` gives `4 / 6 / 8` rings in `[r(1/3), r(1.00)]` while targeting the `<= 5 GB` RAM budget (to be verified at runtime via `peak_rss_kib`).

### Alternative E: Attach `stdout_telemetry` Directly on `Warp3dSolution` (`lib.rs`, `results.rs`, `runner.rs`)

*   **Pros:** Exposes cutback and non-convergence counters on every `Warp3dSolution` for both live `run_warp3d` calls and offline `results::read_results_dir` calls without adding a new runner function.
*   **Cons:** Requires edits across three `crates/warp3d/src/` files (`lib.rs`, `results.rs`, `runner.rs`) and mixes subprocess-only runtime metrics (Linux `/proc/<pid>/status` `VmHWM` peak RSS, wall-clock seconds) with solver-agnostic result structs.
*   **Reason for Rejection:** Keeping `#[doc(hidden)] pub` `Warp3dRunTelemetry` + `run_warp3d_with_telemetry` strictly inside `runner.rs` captures child-process `VmHWM` peak RSS and full stdout/stderr before `LogTail` truncation while keeping `lib.rs`, `results.rs`, `deck.rs`, and `ffs.rs` untouched as a PR-scope boundary.

### Alternative F: Celik (2008) Fixed-Point Iteration, Silent 2-Grid Extrapolation Fallback, or Composite Simpson Quadrature

*   **Pros:** Fixed-point iteration and Simpson quadrature follow common textbook pseudocode; silent 2-grid fallback avoids test failures when grids oscillate.
*   **Cons:** Celik's fixed-point iteration can oscillate or stall for unequal refinement ratios; silent 2-grid fallback masks non-asymptotic or broken grids instead of failing loud; composite Simpson quadrature introduces unnecessary discretization error across the slope discontinuity (cusp) where two Normal CDFs cross.
*   **Reason for Rejection:** Replaced by exact monotone bisection on $R(p)$, fail-loud structured `GciError` diagnostics (no 2-grid fallback), and the exact closed-form Normal CDF area integral.

### Alternative G: Appending Tiers 0–4 onto `fracture_benchmarks.rs`, Rewriting Shared `build_2d_crack_mesh`, or Placing V&V Helpers in Upstream `tests/oracle/`

*   **Pros:** Avoids adding a second integration-test binary or standalone Sneddon builder; centralizing math helpers in `tests/oracle/` could share them with upstream solver tests.
*   **Cons:** Appending ~1,000+ lines onto the existing 2,318-line `fracture_benchmarks.rs` expands `fracture_benchmarks.rs` beyond 3,300 lines and mixes Tier 3 parity with V&V 10.1 verification; rewriting `build_2d_crack_mesh` risks regressing existing Sneddon, CCT, and semi-elliptical benchmarks; editing `tests/oracle/` or `docs/verification.md` causes recurring merge conflicts when rebasing `warp3d/develop` onto upstream `develop`.
*   **Reason for Rejection:** Shared builders move to `crates/warp3d/tests/common/mod.rs` while the V&V suite lives in `crates/warp3d/tests/vv10/main.rs` and upstream `tests/oracle/` stays untouched.

### Alternative H: Validating Tier 4 Against Dodds, Carpenter & Sorem (1988) SE(B) Curves, Ductile Burst Load `P_c`, or Mixing Approach 1 & Approach 2

*   **Pros:** Dodds (1988) is a well-known WARP3D validation reference; maximum/burst load $P_c$ is a common FFS engineering metric.
*   **Cons:** SE(B) bypasses `mesh.crack` (`PlateSurface`), raw Dodds (1988) tables are not present in the repository, ASTM E1820 $\eta$-inferred $J$ is not independent of CMOD, full-curve validation exceeds ASME V&V 10.1 §8 scalar Eq. (1), burst load $P_c$ confounds stationary-crack plasticity with unmodeled ductile tearing, and mixing Approach 1 SME intervals with Approach 2 input-uncertainty propagation violates ASME V&V 10.1 §8–§9 separation.
*   **Reason for Rejection:** Tier 4 strictly follows ASME V&V 10.1 §8 Approach 1 on a single directly measured scalar pre-tearing CMOD from a public-domain NASA surface-cracked tension plate report, directly exercising `mesh.crack` (`PlateSurface`) and stationary-crack `mises` plasticity.

### Alternative I: Shipping NASA Specimen Structs and Stub Validation Tests in Part A

*   **Pros:** Allows scaffolding `tier4_validation.rs` in the Part A commits alongside Tiers 0–3.
*   **Cons:** Mixes Part A verification deliverables with Part B validation execution and risks "ghost validation" if stub tests pass in CI before live Tier 4 runs are executed.
*   **Reason for Rejection:** Part A ships only data-agnostic Approach 1 math/utilities and the pre-registered `NASA/TM-2012-217456` protocol marked `PENDING PART B DATA — NOT YET VALIDATED`, while `tier4_validation.rs` lands in Part B.

### Alternative J: Using `nlgeom = true` with True Stress-Strain, Incompatible Small-Strain True Inputs, or the `252.0 kN` Tearing-Initiation Anchor

*   **Pros:** `nlgeom = true` + true stress-strain matches WARP3D Lab-4 (Table 3 p. 31); `252.0 kN` is the headline tearing-initiation load cited in Table 2 (p. 27).
*   **Cons:** Lab-4 used a keyhole crack tip, whereas `crates/warp3d/src/deck.rs:93-97` documents severe inner-ring blunting droop and geometric stiffening when `nlgeom = true` is used on sharp collapsed `Hex20` crack tips; mixing `nlgeom = false` with true stress-strain is explicitly flagged as incompatible in NASA/TM-2012-217456 §4.3.5 (p. 47); and at `251.8–252.0 kN`, `0.5 mm` of local ductile tearing had already occurred at $\phi = 17^\circ$ (p. 9 & §4.1 p. 17), violating Tier 4's stationary-crack Non-Goal.
*   **Reason for Rejection:** Locked `nlgeom = false` + `eng_to_eng_plastic` (matching NASA §6 Recommended Practices and WARP3D Lab-1/Lab-7) and locked the strictly pre-tearing scalar anchor at `Force = 240.3 kN` (`CMOD_exp = 0.10312 mm`, Table A2 p. 74).

## Non-Functional Requirements

*   **Workstation Memory & Wall-Clock Limits:**
    *   Peak WARP3D subprocess memory must stay $\le 5\text{ GB}$ (`peak_rss_kib <= 5 * 1024 * 1024` verified on Linux/WSL2 via `/proc/<pid>/status` `VmHWM`), leaving safe headroom under the 7.7 GB WSL 2 limit.
    *   Total wall-clock time for the serialized live Tier 2 suite (Studies 2A, 2B, 2C) must stay $\le 20\text{ min}$, with the finest Grid 1 EPFM solve (`8,576` Hex20) $\le 10\text{ min}$.
    *   Process-global `WARP3D_LIVE_LOCK: Mutex<()>` enforces strict sequential execution of live WARP3D subprocesses even when `cargo test` runs tests across multiple threads.
    *   Offline Tier 0 tests (`cargo test -p fieldcraft-mesh --lib` and `cargo test -p fieldcraft-warp3d --test vv10`) target `< 5 s` with no WARP3D binary installed.
*   **Determinism & Wasm Compatibility:**
    *   All mesh generation (`legacy` and `uniform` profiles), coordinate maps (`libm::pow`), set sorting, and V&V math (`ThreeGridGci`, closed-form CDF area metric) must be bit-for-bit deterministic across platforms (no hash-map iteration into outputs, no thread-count-dependent summation).
    *   Both `fieldcraft-mesh` and `fieldcraft-warp3d` (including `generate_uniform_crack_mesh` and the `wasm32` stub of `run_warp3d_with_telemetry`) must continue building cleanly for `wasm32-unknown-unknown`.
*   **No-Panic & Safe Rust Enforcement:**
    *   All production code in `crates/mesh/src/crack/` and `crates/warp3d/src/runner.rs` must uphold `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]`.
    *   Hostile inputs (`level < 2`, excessive element counts, non-finite inputs, zero/negative $\sigma$, missing `/proc/<pid>/status`) return structured `Result` errors or `Option::None` and never panic.
*   **Rebase Isolation & Rollback Safety:**
    *   Zero lines changed in all upstream `tangency-labs/fieldcraft` files (Technical Plan §1), `Cargo.toml`, `Cargo.lock`, `CrackParams`, `crates/warp3d/src/{lib.rs,deck.rs,results.rs,ffs.rs,fracture.rs}`.
    *   `generate_crack_mesh(&params)` remains bit-for-bit identical to pre-refactor output; rollback of the entire V&V package is a revert of fork-only commits with zero schema or `.fieldcraft` file-format impact.
*   **Diagnostics & Artifact Retention:**
    *   When `FIELDCRAFT_VV_ARTIFACTS_DIR` is set (or on test failure), generated `.inp` decks are preserved via `deck_path: Some(...)` alongside printed binary provenance, element/node/equation counts, elapsed time, peak RSS, cutback/non-convergence counts, and per-ring `J` tables.

## Risks & Mitigations

*   **Grid 1 (`k = 4`) `CrackParams` Ceiling & PARDISO Memory Growth:** `n_rings = 12` and `n_sectors = 16` hit the upper bounds of `CrackParams`, and PARDISO fill-in memory scales super-linearly with DOFs. *Mitigation:* If Grid 1 (`8,576` Hex20) approaches the `5 GB` WSL 2 RSS cap, cap Grid 1 PARDISO threads to `2` to cut per-thread scratch memory; if `k = 4` fails `GCI_21 <= 1.0%`, triage mesh grading or domain extent rather than attempting `k = 5`.
*   **Platform-Dependent `VmHWM` Memory Guard:** `/proc/<pid>/status` (`VmHWM`) is Linux-only, so `peak_rss_kib` returns `None` on Windows/macOS and on sub-10 ms solves that exit before polling. *Mitigation:* Sample `/proc/<pid>/status` immediately before `try_wait()` observes exit, and emit an explicit warning line in provenance logs whenever `peak_rss_kib` is `None`.
*   **Unverified WARP3D 18.5.0 Cutback / Non-Convergence Output Phrasing:** Substring matching on `stdout` could miss solver-specific phrasing or messages written to `stderr`. *Mitigation:* Validate the classifier against an intentional forced-cutback WARP3D 18.5.0 run across both `stdout` and `stderr` (classifying `stderr` with the same helper if needed) and cross-check `StaticResult` step load factors against the planned ramp in `harness.rs`.
*   **PR-Scope Exclusion of `results.rs`:** Leaving `crates/warp3d/src/results.rs` unmodified keeps non-`vv10` callers receiving hardcoded `converged: true, cutback: None`. *Mitigation:* Document this as a deliberate PR-scope limit and track wiring cutback/convergence state into `Warp3dSolution` as follow-up work.

## Additional Resources

*   ASME V&V 10.1-2012, *An Illustration of the Concepts of Verification and Validation in Computational Solid Mechanics* (Table 2 cantilever GCI reference; §8.3 Approach 1 Eqs. 1, 13–14).
*   I. N. Sneddon (1946), *The distribution of stress in the neighbourhood of a crack in an elastic solid*, Proc. R. Soc. Lond. A 187, 229–260.
*   API 579-1 / ASME FFS-1 Part 9 and API Technical Report 579-A (May 2025), Eq. (18) / Eq. (22) Option 3 FAD reference benchmarks.
*   NASA/TM-2012-217456, *Analytical Round Robin for Elastic-Plastic Analysis of Surface Cracked Plates: Phase I Results*, D.N. Wells & P.A. Allen, March 2012 (authoritative Part B data source: 2219-T8 aluminum SCT plate, Appendix A pp. 71–74, §4.3.5 p. 47, §6 pp. 69–70).
*   M. Abramowitz & I. A. Stegun (1964), *Handbook of Mathematical Functions*, Eq. 7.1.26 (`erf` rational approximation, max error $1.5 \times 10^{-7}$).
*   Repository docs: `docs/warp3d.md`, `ROADMAP.md`.

## Future Improvements

*   **Uniform refinement for additional crack templates:** Extend `GridProfile::uniform` beyond `PlateSurface` to `PipeAxial`, `PipeCircumferential`, and `PlateThrough` when pipe calculation-verification or pressurized-pipe experimental validation tiers are added.
*   **ASME V&V 10.1 §9 Approach 2 uncertainty propagation:** Add Latin Hypercube or Monte Carlo input-uncertainty propagation (yield strength, crack depth $a$, modulus $E$) if a replicate-specimen experimental dataset becomes available, keeping it strictly separated from §8 Approach 1.
*   **Surfacing cutback/convergence telemetry on `Warp3dSolution` & CLI/UI:** Wire `adaptive_cutbacks`, `non_convergence_notices`, and `peak_rss_kib` into `results.rs` / `Warp3dSolution`, `fieldcraft-cli`, and the desktop solve summary panel in a follow-up PR.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

Implementation is organized into four bisectable commits for **Part A** (Tiers 0–3 plus pre-registered Tier 4 protocol) and one follow-up commit for **Part B** (unblocked — NASA/TM-2012-217456 Appendix A data locked). Module boundaries, public APIs, and invariants are specified below.

### Target Files to Create/Modify

#### Part A — Commit 1: Single-Builder Uniform 3D Crack Mesher (`crates/mesh/src/crack/`)

##### 1. `crates/mesh/src/crack/tube.rs` (Modify)
*   **Type / Scope:** Fork-only Rust library module (`fieldcraft-mesh`, `wasm32`-clean, `#![forbid(unsafe_code)]`, no-panic).
*   **Proposed Changes:**
    *   Add `pub(crate) fn smooth_graded_1d(start: f64, end: f64, n_elems: usize, alpha: f64, gamma: f64) -> Vec<f64>` evaluating $s(u_i) = \alpha u_i + (1 - \alpha) u_i^\gamma$ at $u_i = i / n_{\text{elems}}$ via `libm::pow`, returning `n_elems + 1` strictly increasing coordinates pinned exactly to `start` and `end`.
    *   Add `pub(crate) fn uniform_ring_radii(r_box: f64, n_rings: usize) -> Vec<f64>` returning the `n_rings` outer polar ring radii inside `0.792 * r_box` using $r(u) = 0.792\,R_{\text{box}}(0.20\,u + 0.80\,u^{2.2})$ at $u_i = i / n_{\text{rings}}$ (`i = 1..=n_rings`).
    *   Leave `phi_knot`, `ring_radii`, `BENCHMARK_RING_RATIOS`, `sector_split`, `outer_square_point`, and `graded_1d` untouched so legacy behavior cannot drift.

##### 2. `crates/mesh/src/crack/templates.rs` (Modify)
*   **Type / Scope:** Fork-only Rust library module (`fieldcraft-mesh`).
*   **Proposed Changes:**
    *   Define internal `pub(crate) struct GridProfile` carrying block counts (`n_rings`, `n_trans`, `n_sectors`, `n_phi`, `n_rad`, `n_blend`, `n_lig`, `n_far`, `n_top`) and precomputed 1D coordinate vectors (`ring_radii`, `xi_grid`, `lig_frags`, `u_far_grid`, `top_frags`).
    *   Implement `GridProfile::legacy(dom, params, layout)` reproducing exact existing counts (`n_trans = 1`, `n_rad = 2`) and `ring_radii` / `graded_1d` / `dom.top_frags` vectors, and `GridProfile::uniform_plate_surface(layout, level)` computing `n_rings = 3k`, `n_trans = k`, `n_sectors = 4k`, `n_phi = 4k`, `n_rad = k`, `n_blend = k`, `n_lig = k`, `n_far = k`, `n_top = 2k` with the fixed smooth maps specified in Technical Plan §2.
    *   Refactor `build_surface_domain` to accept `profile: &GridProfile` and read **`n_rings`, `n_sectors`, `n_phi`** (and derived `n_v`, `n_h`, `k_split`) from **`profile` instead of `params`**, as well as `n_rad`, `n_trans`, `n_blend`, `n_lig`, `n_far`, `n_top`, `ring_radii`, `xi_grid`, `lig_frags`, `u_far_grid`, and `top_frags`:
        *   Iterate tube rings over `0..(profile.n_rings + profile.n_trans)`; for `ring_idx >= profile.n_rings`, let `t_idx = ring_idx - profile.n_rings` and `frac = (t_idx as f64 + 0.5 * (iu as f64)) / (profile.n_trans as f64)` (algebraically identical to `0.5 * (iu as f64)` when `n_trans == 1`). Emit `crack_ring_{ring_idx + 1}` sets only for `ring_idx < profile.n_rings`.
        *   Keep element midside nodes at linear chord midpoints `0.5 * (grid[idx] + grid[idx + 1])`.
    *   Wire `build_plate_surface`, `build_pipe_axial`, and `build_pipe_circumferential` to pass `GridProfile::legacy`.
    *   Add `pub(crate) fn build_plate_surface_uniform(params: &CrackParams, layout: ValidatedLayout, summary: CrackSummary, level: usize) -> Result<(CrackMesh, Vec<f64>)>` constructing `GridProfile::uniform_plate_surface`, invoking `build_surface_domain`, and returning `(mesh, profile.ring_radii)`.

##### 3. `crates/mesh/src/crack/mod.rs` (Modify)
*   **Type / Scope:** Fork-only Rust library entry module (`fieldcraft-mesh`).
*   **Proposed Changes:**
    *   Add `n_rad: usize` and `n_trans: usize` to internal `ValidatedLayout` (keeping `CrackParams`, `CrackSummary`, `CrackMesh`, `validate_params`, and `generate_crack_mesh` signatures unchanged).
    *   Extract deterministic set normalization and `validity_gate_elements` into a shared private helper `finalize_crack_mesh(mesh: CrackMesh) -> Result<CrackMesh>` called by both `generate_crack_mesh` and `generate_uniform_crack_mesh`.
    *   Define `pub struct UniformCrackMesh { pub mesh: CrackMesh, pub ring_outer_radii: Vec<f64>, pub refinement_level: usize }` and `pub fn generate_uniform_crack_mesh(params: &CrackParams, level: usize) -> Result<UniformCrackMesh>`:
        *   Reject `level < 2` and templates other than `CrackTemplate::PlateSurface` with `Error::Invalid(...)`.
        *   Compute `estimated_elements = 134 * k^3` (using checked multiplication) and enforce `<= max_crack_elements()` before allocation.
        *   Validate geometry (`a`, `c`, `t`, `width`, `height`, `tube_radius_ratio`, `phi_clustering`), invoke `templates::build_plate_surface_uniform`, finalize via `finalize_crack_mesh`, and return `UniformCrackMesh`.

##### 4. `crates/mesh/src/crack/tests.rs` (Modify)
*   **Type / Scope:** Unit tests (`fieldcraft-mesh`).
*   **Proposed Changes:**
    *   Add a bit-for-bit legacy regression test pinning deterministic checksums / counts / boundary coordinates of `generate_crack_mesh` across all four templates (`PlateSurface`, `PlateThrough`, `PipeAxial`, `PipeCircumferential`) before and after the `GridProfile` refactor.
    *   Add unit tests for `generate_uniform_crack_mesh` verifying `k = 2, 3, 4` exact element counts (`1,072`, `3,618`, `8,576`), exact shared physical ring radii at `u = 1/3` (`ring_outer_radii[k - 1]`) and `u = 1.0` (`ring_outer_radii[3 * k - 1]`), positive Jacobians, guaranteed unconstrained crack-mouth corner node `[0, 0, 0]`, and hostile-input error rejections (`level = 0`, `level = 1`, excessive `level` hitting `max_crack_elements()`, unsupported templates).

#### Part A — Commit 2: Fork-Only WARP3D Subprocess Telemetry (`crates/warp3d/src/runner.rs`)

##### 5. `crates/warp3d/src/runner.rs` (Modify)
*   **Type / Scope:** Fork-only Rust solver runner module (`fieldcraft-warp3d`, `wasm32`-clean stub, `#![forbid(unsafe_code)]`, no-panic).
*   **Proposed Changes:**
    *   Define `#[doc(hidden)] pub struct Warp3dRunTelemetry { pub adaptive_cutbacks: usize, pub non_convergence_notices: usize, pub total_stdout_lines: usize, pub elapsed_secs: f64, pub peak_rss_kib: Option<u64>, pub sample_notices: Vec<String> }`.
    *   Add `#[doc(hidden)] pub fn run_warp3d_with_telemetry(model, step, crack, threads, deck_path, cancel, bin_override) -> Result<(Warp3dSolution, Warp3dRunTelemetry)>` on non-wasm targets, plus a matching `#[cfg(target_arch = "wasm32")]` stub returning `Err(Warp3dError::Unsupported(...))`.
    *   Keep existing `run_warp3d` and `run_warp3d_with_override` delegating to `run_warp3d_inner` and dropping the telemetry tuple element (zero API breakage).
    *   Add a pure helper `classify_output_line(line: &str, seen_loading_step: &mut bool, telemetry: &mut Warp3dRunTelemetry)` called inside `stream_stdout` for every stdout line prior to `LogTail` truncation (and inside `stream_stderr` if a forced-cutback calibration run against WARP3D 18.5.0 confirms notices on `stderr`), setting `seen_loading_step` on the first solver step marker, counting adaptive cutback and Newton non-convergence lines only after `seen_loading_step`, and capping `sample_notices` at 8 lines of `<= 256` UTF-8 bytes.
    *   Add a pure helper `parse_proc_status_vmhwm_kib(contents: &str) -> Option<u64>` and, under `#[cfg(target_os = "linux")]`, sample `/proc/<pid>/status` inside the `CANCEL_POLL_INTERVAL` loop in `run_warp3d_inner` (before `try_wait()` observes exit) to record `peak_rss_kib`.
    *   Add offline unit tests in `runner::tests` verifying zero false positives on echoed input deck banners (`adaptive on`, `adaptive solution on`, `divergence check on`, `nonconvergent solutions`), exact counts on synthetic cutback/non-convergence streams, `sample_notices` cap enforcement, and `parse_proc_status_vmhwm_kib` parsing (valid, malformed, missing).

#### Part A — Commit 3: Shared Test Helpers & Dedicated V&V 10.1 Test Suite (`crates/warp3d/tests/`)

##### 6. `crates/warp3d/tests/common/mod.rs` (Create) & `crates/warp3d/tests/fracture_benchmarks.rs` (Modify Imports)
*   **Type / Scope:** Shared integration-test helper module (`fieldcraft-warp3d`).
*   **Proposed Changes:** Extract `api579a_steel_material`, `crack_mesh_to_model`, `sneddon_penny_ki`, and `bench_threads` from `fracture_benchmarks.rs` into `crates/warp3d/tests/common/mod.rs` and import them in both `fracture_benchmarks.rs` and `vv10/main.rs`.

##### 7. `crates/warp3d/tests/vv10/main.rs` (Create)
*   **Type / Scope:** Cargo integration-test binary root (auto-discovered without touching `Cargo.toml`).
*   **Proposed Changes:** Declare `#[path = "../common/mod.rs"] mod common;` alongside `mod gci; mod harness; mod stats; mod tier0_offline; mod tier1_sneddon; mod tier2_plate_surface;` and shared suite constants (`MAX_WORKSTATION_RSS_KIB = 5 * 1024 * 1024`).

##### 8. `crates/warp3d/tests/vv10/gci.rs` (Create)
*   **Type / Scope:** Pure-Rust V&V calculation verification math module (zero external dependencies).
*   **Proposed Changes:** Implement `ThreeGridInput`, `GciReport`, `GciError` (`NonFinite`, `RatioTooSmall`, `NearZeroReference`, `ZeroDifference`, `Oscillatory`, `Divergent`, `OrderOutOfBounds`, each carrying full `(h, f, r21, r32, eps21, eps32)` diagnostics), and `compute_three_grid_gci(input) -> Result<GciReport, GciError>` solving strictly increasing $R(p) = r_{21}^p (r_{32}^p - 1)/(r_{21}^p - 1) - \epsilon_{32}/\epsilon_{21} = 0$ by 80-iteration bracketed bisection on `(0, 20.0]` (`p_max = 20.0` hard cap) with $F_s = 1.25$ and no silent 2-grid fallback.

##### 9. `crates/warp3d/tests/vv10/stats.rs` (Create)
*   **Type / Scope:** Pure-Rust Approach 1 validation math and data-agnostic Part A utilities.
*   **Proposed Changes:**
    *   Implement pure-Rust `erf_as7126(x)` (Abramowitz–Stegun 7.1.26), `normal_cdf(z)`, `normal_pdf(z)`, `Approach1Input`, `Approach1Result`, `StatsError`, and `approach1_area_metric(input) -> Result<Approach1Result, StatsError>` using exact closed-form $A = |2(\sigma_e - \sigma_m)\phi(z^*) + (\mu_m - \mu_e)(2\Phi(z^*) - 1)|$ with $z^* = (\mu_m - \mu_e)/(\sigma_e - \sigma_m)$ (and $A = |\mu_m - \mu_e|$ when $|\sigma_m - \sigma_e| \le 10^{-12}\max(\sigma_m, \sigma_e)$), normalized by $|w^{\text{exp}}|$.
    *   Implement `eng_to_eng_plastic(young, eng_curve) -> Result<Vec<HardeningPoint>, StatsError>` converting small-strain engineering `(strain, stress)` pairs to `HardeningPoint { strain: eps_p, stress }` via $\varepsilon_{p,\text{eng}} = \varepsilon_{\text{eng}} - \sigma_{\text{eng}} / E$, clamping Point 0 to `0.0` when $|\varepsilon_{\text{eng},0} - \sigma_0 / E| \le 10^{-5}$ (`Plastic::Table` invariant), and rejecting non-finite, negative plastic strain (beyond tolerance), or non-strictly-increasing stress/strain inputs.
    *   Implement `extract_cmod_and_reaction(model, sol, expected_full_load) -> Result<CmodSummary, StatsError>` reading the guaranteed unconstrained `[0, 0, 0]` corner node in `StaticResult::nodes` order to compute $2 u_y(0, 0, 0)$ and verifying quarter-symmetry full-plate axial reaction $2 |R_y|$ matches `expected_full_load` within `1e-4` for both uniform traction and clamped-grip displacement BCs.

##### 10. `crates/warp3d/tests/vv10/harness.rs` (Create)
*   **Type / Scope:** Live WARP3D execution harness, concurrency guard, and post-processing helpers.
*   **Proposed Changes:**
    *   Hold process-global `static WARP3D_LIVE_LOCK: Mutex<()>`, thread resolution via `common::bench_threads()` (with optional `<= 2` thread cap for Grid 1 if RSS nears `5 GB`), optional binary skip vs `FIELDCRAFT_REQUIRE_WARP3D=1` fail-loud check, and optional `.inp` deck preservation under `FIELDCRAFT_VV_ARTIFACTS_DIR` (or temp retention on assertion failure).
    *   Implement `run_serialized_warp3d(tag, model, step, crack)` invoking `fieldcraft_warp3d::runner::run_warp3d_with_telemetry`, printing the standardized provenance header (`path`, `source`, `os/arch`, `threads`, `elems`, `nodes`, `eqs`, `elapsed_secs`, `peak_rss_kib` with explicit notice if `None`, `cutbacks`, `nonconv`, `warnings`), and enforcing `assert_clean_run` (`adaptive_cutbacks == 0`, `non_convergence_notices == 0`, `!sol.domains_truncated`, `sol.step_numbers == (1..=planned_steps)`, zero `>>>`/`>>>>>` warnings in `sol.warnings`, `StaticResult` step load-factor parity, global equilibrium `||applied_total + reaction_total||_2 / ||applied_total||_2.max(1e-12) <= 1e-4`, and Linux `peak_rss_kib <= 5 * 1024 * 1024`).
    *   Implement `radial_width_weighted_j(rings, ring_outer_radii, exclude_inner_count)` computing $\bar{J} = \sum J_i \Delta r_i / \sum \Delta r_i$, printing `(ring, r_in/a, r_out/a, J, K_J)` and spread, plus `run_ffs_shadow_audit(...)` calling unmodified `crates/warp3d/src/ffs.rs` with both `RingExclusion::Count { count: k }` and `RingExclusion::Auto` and returning the diagnostic shadow-audit delta.

##### 11. `crates/warp3d/tests/vv10/tier0_offline.rs` (Create)
*   **Type / Scope:** Default CI offline tests (no WARP3D binary required; target `< 5 s`).
*   **Proposed Changes:**
    *   Verify `ThreeGridGci` against ASME V&V 10.1-2012 Table 2 ($p = 2.00256154$, $\text{GCI} = 0.00128381$, band `(12.9750, 13.0083) mm`) to $\le 10^{-6}$ and exercise every `GciError` variant.
    *   Verify `approach1_area_metric` against ASME V&V 10.1-2012 §8.3 ($M = 5.3\%$), the combined unequal-mean / unequal-variance reference ($\mu_m = 1, \sigma_m = 1, \mu_e = 0, \sigma_e = 2 \implies A = 1.1666309$), equal-variance shift, zero-mean unequal-variance $\sqrt{2/\pi}|\sigma_m - \sigma_e|$, symmetry, scaling, and invalid-input errors to $\le 10^{-5}$.
    *   Verify `eng_to_eng_plastic` (using a generic synthetic 5-decimal-rounded engineering curve with Point 0 clamp, negative/non-monotonic/non-finite rejection) and `extract_cmod_and_reaction` (synthetic `StaticResult` with corner `[0, 0, 0]`, traction and clamped-grip `2 * |R_y|` reaction checks).
    *   Verify `generate_uniform_crack_mesh` preflight invariants on Tier 2 `PlateSurface` (`8t x 8t`, `tube_radius_ratio = 0.15`, `k = 2, 3, 4`): exact `1,072 / 3,618 / 8,576` counts, unclamped `R_box = 0.15a`, exact shared physical ring boundaries at `u = 1/3` and `u = 1.0`, positive Jacobians, and valid `.inp` deck generation via `write_deck`.

##### 12. `crates/warp3d/tests/vv10/tier1_sneddon.rs` (Create)
*   **Type / Scope:** `#[ignore]` live WARP3D 18.5.0 code verification test.
*   **Proposed Changes:**
    *   Implement a standalone uniform 1/8-symmetry pressurized penny-crack builder (`Hex8`/`Wedge6`, `l3disop`, leaving `build_2d_crack_mesh` in `fracture_benchmarks.rs` untouched) with pinned `a = 0.01 m`, `E = 200 GPa`, `nu = 0.30`, `pressure = 100 MPa`, `R/a = H/a = 40` (plus `R/a = 30`), `d_box = 0.35 * a`, and uniform refinement triplet `m in {2, 3, 4}` (`r_32 = 1.500`, `r_21 = 1.333`, `n_rings = 3m` inside `0.46 * d_box`, `n_trans = m`, `n_ang = 4m`, `n_left = 2m`, `n_right = 4m`, `n_top = 4m`, `n_theta = 4m`).
    *   Run serialized live WARP3D solves for: (a) `R/a = 30` vs `40` truncation bias check (`< 0.02%`) and (b) the 3-grid uniform triplet over the fixed physical annulus `[r(1/3), r(1.00)]` (WARP3D Rings `(m+1)..=3m`).
    *   Extract `K_J` (never `Method-1 II8 K_I`), assert strict monotone `ThreeGridGci` with `GCI_21 <= 1.0%`, and assert infinite-body analytical agreement `|K_extrap - K_sneddon| / K_sneddon <= 0.5%`.
    *   Include an intentional forced-cutback calibration test verifying WARP3D 18.5.0's actual `stdout`/`stderr` cutback/non-convergence output against `runner.rs`.

##### 13. `crates/warp3d/tests/vv10/tier2_plate_surface.rs` (Create)
*   **Type / Scope:** `#[ignore]` live WARP3D 18.5.0 calculation verification tests (`PlateSurface`, `8t x 8t`, `a/t = 0.40`, `a/c = 0.25`, `tube_radius_ratio = 0.15`, `rings = Some(3 * k)`, `ring_start = Some(1)`).
*   **Proposed Changes:**
    *   **Study 2A (`live_tier2_plate_surface_elastic_spatial_gci`):** Run `Procedure::Static` at remote tension `1.0 * sigma_YS = 413.685 MPa` across `k = 2, 3, 4`, extract deepest-point radial-width-weighted $\bar{J}_e \to K_J$, assert strict monotone `GCI_21 <= 1.0%`, and print per-ring table + `ffs.rs` shadow-audit delta.
    *   **Study 2B (`live_tier2_plate_surface_epfm_load_step_convergence`):** Run Grid 2 (`k = 3`, `3,618` Hex20) `NonlinearStatic` (`nlgeom = false`, `nl.tolerances.force = 1.0e-6`) to $1.25\,\sigma_{YS}$ across `25 / 50 / 100` steps with `increment_interval = 1 / 2 / 4`, plus one tolerance-floor check at `1.0e-4` vs `1.0e-6` confirming iterative error `<= 0.01 |J_80 - J_40|`. Extract deepest-point $\bar{J}(\sigma_m / \sigma_{YS} = 1.00)$ at exact steps `20 / 40 / 80`, assert temporal `GCI_t <= 1.0%`, and evaluate unmodified `ffs.rs` Option 3 `K_{r,\text{allow}}` and `reserve_factor` (pinned `K_mat = 100 MPa*sqrt(m)`) sensitivity.
    *   **Study 2C (`live_tier2_plate_surface_epfm_spatial_gci`):** Run `k = 2, 3, 4` `NonlinearStatic` (`nlgeom = false`, `nl.tolerances.force = 1.0e-6`) ramped directly to $\sigma_m / \sigma_{YS} = 1.00$ in `N_spatial` steps (hardcoded constant pinned from Study 2B, default `40`) with `every_step: None, increment_interval: None`. Evaluate a Study 2C outcome enum (`MonotoneGci(GciReport)` vs `NoiseFloorDominated`): assert `GCI_21 <= 1.0%`, permitting `NoiseFloorDominated` strictly when `compute_three_grid_gci` returns `GciError::Oscillatory | ZeroDifference | Divergent`, total 3-grid relative spread is `<= 0.5%`, and a lazy self-contained Grid 2 `1e-4` vs `1e-6` convergence-floor check inside Study 2C confirms `|J_2(1e-4) - J_2(1e-6)| / |J_2(1e-6)| <= 1e-3` (never fabricating `p` or falling back to 2-grid extrapolation), print per-ring diagnostics, and log the `ffs.rs` `RingExclusion::Auto` shadow-audit delta.

#### Part A — Commit 4: V&V Plan, Evidence Register & Doc Reconciliation (`docs/`)

##### 14. `docs/warp3d.md` (Modify)
*   **Type / Scope:** Fork documentation (`docs/`).
*   **Proposed Changes:** Reconcile line 141 (replace the stale tight-tube `r <= 0.05a` / Rings 2–5 prescription with guidance aligned to `crates/warp3d/src/ffs.rs:77-95` outer plateau rings), correct `crack_tip_coincident` to `crack_tip_tied` on line 149 (`templates.rs:845`), and add a cross-link to [warp3d_vv10_plan.md](./warp3d_vv10_plan.md).

##### 15. `docs/warp3d_vv10_plan.md` (Create)
*   **Type / Scope:** ASME V&V 10.1-2012 V&V Plan and evidence register (`docs/`).
*   **Proposed Changes:** Author all eight sections defined in Technical Plan §6, populated with the measured live Tier 0–3 outputs (binary provenance, wall times, peak RSS, `p`, `GCI_21`, `GCI_t`, ring spreads, shadow-audit deltas, and `8t x 8t` vs `16t x 16t` geometry table), with Tier 3 explicitly labeled non-validation cross-code parity and Tier 4 pre-registered under status `PENDING PART B DATA — NOT YET VALIDATED`.

#### Part B — Follow-Up Commit (Unblocked — NASA/TM-2012-217456 Appendix A)

##### 16. `crates/warp3d/tests/vv10/tier4_validation.rs` (Create; wired in `crates/warp3d/tests/vv10/main.rs`)
*   **Type / Scope:** `#[ignore]` live physical validation test (`fieldcraft-warp3d`).
*   **Proposed Changes:**
    *   Transcribe verbatim **NASA/TM-2012-217456** (Phase I Results, March 2012, Wells & Allen, Appendix A pp. 71–74) specimen and modeling inputs from the Appendix table below:
        *   **Geometry (`PlateSurface`, Fig. 1 p. 71 & Fig. 3 p. 72):** `t = 0.00950 m` ($B = 9.50\text{ mm}$), `width = Some(0.04441)` m (half-width $W/2 = 88.82/2\text{ mm}$), `height = Some(0.08890)` m (half-height $L/2 = 203.2 - 114.3 = 88.9\text{ mm}$), `a = 0.00617 m`, `c = Some(0.00635)` m ($2c = 12.70\text{ mm}$), `tube_radius_ratio = 0.15`, `TipConnectivity::Untied`, `MidsidePosition::Midpoint`, generated via `generate_uniform_crack_mesh(&params, 3)`.
        *   **Material (Appendix A p. 71 & Table A2 p. 74):** `E = 74.46e9 Pa`, `nu = 0.33`, 17-point Lab-1 WARP3D engineering `(strain, stress)` table converted via `eng_to_eng_plastic` and paired with `nlgeom = false`.
        *   **BCs, Load & Gauge (Table 3 p. 31, Fig. 2 p. 9, Table A2 p. 74):** Uniform remote traction `Load::Pressure` on `load_end` ($\sigma_{\text{remote}} = 240.3\text{ kN} / (0.08882 \times 0.00950)$), `40` uniform `NonlinearStatic` steps (`nl.tolerances.force = 1.0e-6`), `y_gauge = 0.0` ($\text{CMOD} = 2 u_y(0, 0, 0)$).
        *   **Discretization & Validation Gate:** Run a fast linear-elastic `k = 3` vs `k = 4` CMOD check on the NASA geometry; run Grid 2 (`k = 3`, `3,618` Hex20) EPFM solve, assert `assert_clean_run`, full-plate reaction `2 * |R_y|` matches `240.3 kN` within `1e-4`, and Approach 1 normalized CDF area metric $M \le 10\%$ against locked pre-tearing scalar `CMOD_exp = 0.10312 mm` with $\Delta^{\text{exp}} = 3.0\% \times w^{\text{exp}}$ and $\Delta^{\text{mod}} = 4.5\% \times w^{\text{mod}}$ (triggering a conditional `k = 4` EPFM check if $M > 7\%$; also log non-gating `30–150 kN` elastic stiffness vs `2,676 kN/mm ± 2.5%`).

##### 17. `docs/warp3d_vv10_plan.md` (Modify in Part B)
*   **Type / Scope:** V&V evidence register (`docs/`).
*   **Proposed Changes:** Record Part B live validation evidence (measured vs simulated CMOD at `240.3 kN`, elastic `k = 3` vs `k = 4` CMOD delta, pre-registered $\Delta = 3\sigma$ intervals, $A$, $M$, `2 * |R_y|` check, peak RSS, wall time, exact NASA/TM-2012-217456 table/page citations) and update Tier 4 status from `PENDING PART B DATA — NOT YET VALIDATED` to `VALIDATED`.

### Appendix: Locked Part B Input Data (NASA/TM-2012-217456 Table A2, p. 74)

Verify these 17 Lab-1 WARP3D engineering points once against the source PDF before running Part B:

| Point | Strain `[mm/mm]` | Stress `[MPa]` |
| --- | --- | --- |
| 1 | `0.00426` | `317.0` |
| 2 | `0.00540` | `361.1` |
| 3 | `0.00609` | `375.4` |
| 4 | `0.00721` | `386.0` |
| 5 | `0.00835` | `391.8` |
| 6 | `0.00954` | `396.2` |
| 7 | `0.01057` | `399.6` |
| 8 | `0.01159` | `402.9` |
| 9 | `0.01247` | `405.1` |
| 10 | `0.01362` | `408.5` |
| 11 | `0.01481` | `411.4` |
| 12 | `0.01578` | `414.3` |
| 13 | `0.02600` | `437.4` |
| 14 | `0.03613` | `454.4` |
| 15 | `0.04666` | `464.8` |
| 16 | `0.05645` | `469.8` |
| 17 | `0.06377` | `472.2` |

#### Rebase & Scope Boundary (Must Remain 0 Lines Changed)
*   **Upstream Rebase Boundary:** `Cargo.toml`, `Cargo.lock`, `crates/warp3d/Cargo.toml`, `crates/mesh/src/lib.rs`, `crates/engine/**`, `crates/model/**`, `crates/decks/**`, `crates/solver/**`, `crates/io/**`, `crates/ui-egui/**`, `tests/oracle/**`, and `docs/verification.md`.
*   **PR-Scope Boundary (Fork-Only):** `crates/warp3d/src/{lib.rs,deck.rs,results.rs,ffs.rs,fracture.rs}`.

### Verification Plan

All Cargo commands run using the repo's configured `slot-4` target directory (`sccache` enabled, never creating ad-hoc `target-*` folders):

*   **Compilation & Wasm Check:**
    *   `cargo check -p fieldcraft-mesh -p fieldcraft-warp3d --tests --message-format=short`
    *   `cargo check -p fieldcraft-mesh -p fieldcraft-warp3d --target wasm32-unknown-unknown --message-format=short`
*   **Offline Unit & Tier 0 CI Tests (no WARP3D binary required, target `< 5 s`):**
    *   `cargo test -p fieldcraft-mesh --lib crack --message-format=short` (legacy bit-for-bit snapshot + uniform `k = 2, 3, 4` invariants + hostile-input errors)
    *   `cargo test -p fieldcraft-warp3d --lib runner --message-format=short` (stdout/stderr telemetry classifier + `VmHWM` parser)
    *   `cargo test -p fieldcraft-warp3d --test vv10 --message-format=short` (ASME V&V 10.1 Table 2 & §8.3 math checks, `1.1666309` reference, `eng_to_eng_plastic`, CMOD extraction, uniform mesh preflight)
*   **Static Analysis & Formatting:**
    *   `cargo fmt --all -- --check`
    *   `cargo clippy -p fieldcraft-mesh -p fieldcraft-warp3d --all-targets -- -D warnings`
*   **Rebase-Isolation Diff Audit:**
    *   `git diff --stat` confirms zero modified files outside `crates/mesh/src/crack/`, `crates/warp3d/src/runner.rs`, `crates/warp3d/tests/common/mod.rs`, `crates/warp3d/tests/fracture_benchmarks.rs`, `crates/warp3d/tests/vv10/`, `docs/warp3d.md`, and `docs/warp3d_vv10_plan.md`.
*   **Live WARP3D 18.5.0 Integration Gate (Workstation / WSL 2):**
    *   `FIELDCRAFT_REQUIRE_WARP3D=1 cargo test -p fieldcraft-warp3d --test vv10 -- --ignored --nocapture`
    *   Acceptance criteria verified from live run output and transcribed into `docs/warp3d_vv10_plan.md`:
        *   Peak RSS `<= 5 GB` (`VmHWM`), total Tier 2 wall time `<= 20 min`, Grid 1 EPFM wall time `<= 10 min`.
        *   Zero adaptive cutbacks, zero Newton non-convergence notices, `!domains_truncated`, complete step numbers, global equilibrium `<= 1e-4`.
        *   Tier 1 Sneddon: truncation `< 0.02%`, strict monotone `GCI_21 <= 1.0%`, infinite-body agreement `<= 0.5%`.
        *   Tier 2 `PlateSurface`: elastic strict monotone `GCI_21 <= 1.0%`, temporal `GCI_t <= 1.0%`, EPFM spatial `GCI_21 <= 1.0%` (or verified `NoiseFloorDominated` with `<= 0.5%` spread), plus logged `ffs.rs` `RingExclusion::Auto` shadow-audit delta.
        *   *(Part B)* Tier 4 scalar pre-tearing CMOD (`240.3 kN`, `CMOD_exp = 0.10312 mm`): `2 * |R_y|` match `<= 1e-4` and Approach 1 area metric `M <= 10%`.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
