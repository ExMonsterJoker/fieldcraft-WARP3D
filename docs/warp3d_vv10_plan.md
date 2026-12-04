# WARP3D 18.5.0 ASME V&V 10.1-2012 Verification & Validation Plan and Evidence Register

> **Scope & Status:** This document is the live ASME V&V 10.1-2012 plan and evidence register for FieldCraft's `fieldcraft-mesh` crack-tube mesher and `fieldcraft-warp3d` fracture/FFS pipeline against **WARP3D 18.5.0**.
> **Part A (Tiers 0–3)** is complete and recorded below. **Part B (Tier 4 experimental validation)** is **PENDING PART B DATA — NOT YET VALIDATED**.

---

## 1. Glossary & Nomenclature

| Symbol / Term | Definition | Units |
| :--- | :--- | :--- |
| $a, c, t$ | Surface-crack depth ($a$), half-length ($c$), and plate thickness ($t$) | $\text{m}$ |
| $E, \nu, E'$ | Young's modulus ($E$), Poisson's ratio ($\nu$), and plane-strain modulus $E' = E / (1 - \nu^2)$ | $\text{Pa}$ (or $\text{MPa}$) |
| $J, K_J$ | Domain-integral energy release rate $J$ and equivalent stress intensity factor $K_J = \sqrt{E' J}$ | $\text{J/m}^2$, $\text{MPa}\sqrt{\text{m}}$ |
| $J_{\text{weighted}}$ | Radial-width-weighted mean $J$ over the selected outer plateau rings | $\text{J/m}^2$ |
| $k, m$ | Uniform 3D mesh refinement factor ($k \in \{2, 3, 4\}$ for `PlateSurface` $134 k^3$ Hex20; $m \in \{2, 3, 4\}$ for Sneddon tube) | — |
| $h$ | Representative normalized mesh spacing ($h \propto 1/k$ or $1/m$) | — |
| $p$ | Observed order of convergence (Roache 3-grid GCI / generalized Newton solve for non-constant refinement ratio $r_{21} \ne r_{32}$) | — |
| $\text{GCI}_{21}$ | Roache Grid Convergence Index ($F_s = 1.25$) between fine ($1$) and medium ($2$) grids | $\%$ |
| $\text{AR}$ | Asymptotic-range ratio $\text{GCI}_{32} / (r_{21}^p \, \text{GCI}_{21}) \approx 1.0$ | — |
| $\sigma_{YS}, L_r, K_r$ | Yield stress ($\sigma_{YS}$), reference-stress load ratio ($L_r = \sigma / \sigma_{\text{ref}}$), and Option 3 FAD toughness ratio ($K_r = K_{J,e} / K_{\text{mat}}$) | $\text{MPa}$, — |
| $K_{r,\text{allow}}, \text{RF}$ | Option 3 allowable toughness ratio $\sqrt{J_e / J_{\text{ep}}}$ and reserve factor ($\text{RF}$) | — |
| `RingExclusion::Auto` | Adaptive outer-plateau ring selector (`crates/warp3d/src/ffs.rs`) for $\ge 7$ concentric rings | — |

---

## 2. Model Hierarchy & Pipeline Scope

Verification and validation proceed across five hierarchical tiers, isolating mesher geometry, deck emission, solver numerics, and experimental scatter:

1. **Tier 0 — Offline Contract, Mesher & Formula Verification (`crates/warp3d/tests/vv10/tier0_offline.rs`):**
   - Bit-for-bit regression guard on legacy `generate_crack_mesh` (`legacy_generate_crack_mesh_is_bit_for_bit_preserved` in `crates/mesh/src/crack/tests.rs`).
   - Uniform `PlateSurface` mesh scaling ($134 k^3$ Hex20 for $k = 2, 3, 4$), shared physical ring radii, unconstrained `[0, 0, 0]`, and hostile-parameter rejection.
   - Exact Roache GCI math (`tier0_roache_gci_synthetic_and_constant_ratio`), `RingExclusion::Auto` synthetic drift selector, Option 3 $K_{r,\text{allow}}$ / $\text{RF}$ math, and `norm res tol` `%`-unit deck emission checks.
2. **Tier 1 — Analytical Code Verification (`crates/warp3d/tests/vv10/tier1_sneddon.rs`):**
   - **Forced-cutback runner calibration:** Intentionally under-resolved nonlinear steps to calibrate `Warp3dRunTelemetry` cutback and non-convergence detection.
   - **Sneddon penny-shaped crack:** Embedded circular crack ($a = 0.02\text{ m}$) in an infinite elastic body ($R/a = 30$ vs $40$ domain-truncation bias check, followed by $m = 2, 3, 4$ spatial GCI against closed-form $K_I = (2/\pi)\sigma\sqrt{\pi a}$).
3. **Tier 2 — Solution Verification on 3D Surface-Crack Benchmark (`crates/warp3d/tests/vv10/tier2_plate_surface.rs`):**
   - **Study 2A (Elastic spatial GCI):** $k = 2, 3, 4$ ($1,072 / 3,618 / 8,576$ Hex20) under linear-elastic tension.
   - **Study 2B (Temporal step-refinement GCI & tolerance floor):** Fixed $k = 3$ ($3,618$ Hex20) at $N = 25, 50, 100$ equal steps (evaluating at matching load Step $20, 40, 80$) plus $N = 50$ iterative-tolerance floor check (`1e-4` vs `1e-6` relative force residual).
   - **Study 2C (EPFM spatial GCI):** $k = 2, 3, 4$ ($1,072 / 3,618 / 8,576$ Hex20) under incremental $J_2$ (`mises`) plasticity at $\sigma_{\text{peak}} = 500\text{ MPa}$ over $N = 50$ steps.
4. **Tier 3 — Cross-Reference / Literature Benchmark Classification:**
   - Existing `fracture_benchmarks.rs` comparisons against published API TR 579-A (May 2025) and Newman–Raju handbooks. **Explicitly classified as Non-Validation Code/Solution Cross-Checks** under ASME V&V 10.1-2012 (published handbooks/other-solver tables are not physical experiments).
5. **Tier 4 — Physical Validation (`tier4_validation.rs`, Part B — Pre-Registered):**
   - Blind comparison against NASA/TM-2012-217456 Approach 1 ($J_{\text{1c}}$ / fracture-load experiments) once Part B experimental inputs and specimen geometries are supplied.

---

## 3. PIRT & System Response Quantity (SRQ) Register

| Tier / Study | Primary SRQ | Secondary SRQs | Target / Gate |
| :--- | :--- | :--- | :--- |
| Tier 0 | Unit / formula invariants | Deck `norm res tol`, GCI solver, `RingExclusion::Auto` | 100% deterministic pass on trunk |
| Tier 1 (Calib) | Cutback & non-conv counts | Telemetry parser accuracy | `cutbacks >= 1`, `nonconv >= 1` |
| Tier 1 (Sneddon) | $K_J$ (mid-front, $s \approx 0.5$) | $\text{GCI}_{21}(K_J)$, $p$, truncation bias ($R/a=30$ vs $40$) | $\text{GCI}_{21} \le 1.0\%$, $\lvert K_{\text{extrap}} - K_{\text{exact}} \rvert \le 0.5\%$, bias $< 0.02\%$ |
| Tier 2 (2A Elastic) | $K_J(\phi = 90^\circ)$ | $\text{GCI}_{21}(K_J)$, $p$, Auto shadow delta | $\text{GCI}_{21}(K_J) \le 0.5\%$, $0$ cutbacks/nonconv |
| Tier 2 (2B Temporal) | $J(\phi = 90^\circ)$ at matching load | $\text{GCI}_{t}(J)$, $p_t$, Option 3 $K_{r,\text{allow}}$ / $\text{RF}$, tolerance floor | $\text{GCI}_t(J) \le 1.0\%$, $\text{rel\_iter\_err} \le 10^{-3}$ & $\le 0.10 \lvert J_{80} - J_{40}\rvert$ |
| Tier 2 (2C EPFM) | $K_J(\phi = 90^\circ)$ & $J(\phi = 90^\circ)$ | $\text{GCI}_{21}(K_J)$, $\text{GCI}_{21}(J)$, $p$, ring spread | $\text{GCI}_{21}(K_J) \le 1.0\%$, $0$ cutbacks/nonconv |
| Tier 4 (Part B) | Critical load / $J_{\text{mat}}$ match | $\lvert E \rvert = \lvert S - D \rvert$ vs $u_{\text{val}} = \sqrt{u_{\text{num}}^2 + u_{\text{input}}^2 + u_D^2}$ | Pre-registered in §8 (`PENDING PART B DATA`) |

---

## 4. Uncertainty Ledger

- **Iterative convergence tolerance units (`%` vs ratio):** WARP3D's `convergence test norm res tol <val>` interprets `<val>` as a **percentage** (`ratio * 100`). Setting `nl.tolerances.force = 1.0e-4` writes `norm res tol 1.0000e-4` ($10^{-4}\% = 10^{-6}$ relative force residual), which is used for all primary Tier 2 EPFM solves. Tolerance-floor checks in Study 2B use `1.0e-2` ($10^{-4}$ relative residual).
- **WARP3D stdout $J$ precision:** WARP3D prints $J$ values to 4 significant digits in standard output ($\sim 5 \times 10^{-4}$ relative quantization). Accordingly, Study 2B bounds iterative tolerance error by both `rel_iter_err <= 1.0e-3` and `iter_err <= 0.10 * |J_80 - J_40|`.
- **Discretization uncertainty ($u_{\text{num}}$):** Quantified via Roache 3-grid $\text{GCI}_{21}$ ($F_s = 1.25$) for spatial ($k = 2, 3, 4$) and temporal ($N = 25, 50, 100$) refinements, verifying asymptotic range $\text{AR} \approx 1.0$.
- **Peak RSS telemetry (`VmHWM`):** Linux/WSL2 hosts sample `/proc/<pid>/status` (`VmHWM`) via `parse_proc_status_vmhwm_kib`. Native Windows runs report `peak_rss_bytes: None` cleanly without dead-code warnings or panics. Grid 1 ($k = 4$) EPFM runs cap `threads = Some(4)` to keep memory well under 5 GB.

---

## 5. Defect-Isolation Matrix

| Failure Signature | Isolated Component | Diagnostic Check |
| :--- | :--- | :--- |
| Wrong element count, degenerate Jacobian, non-shared ring radii | `fieldcraft-mesh` (`crates/mesh/src/crack/`) | `cargo test -p fieldcraft-mesh --lib crack` |
| Missing `norm res tol`, wrong node/BC sets, tied/untied mismatch | `fieldcraft-warp3d` deck writer | `cargo test -p fieldcraft-warp3d --test vv10 tier0_offline` |
| WSL2 pipe hang, missed cutback/non-conv line, `VmHWM` parse error | `crates/warp3d/src/runner.rs` | `cargo test -p fieldcraft-warp3d --lib runner` & `live_tier1_runner_forced_cutback_calibration` |
| Analytical $K_I$ mismatch, domain truncation bias, spatial $p \ne 2$ | `warp3d.exe` + Sneddon deck / domain integration | `live_tier1_sneddon_code_verification` |
| EPFM radial ring drift or coarse-step $\beta$ inflation | Incremental $J_2$ plasticity stepping / ring selection | Studies 2B & 2C + `RingExclusion::Auto` shadow comparison |

---

## 6. Geometry Split Table ($8t \times 8t$ vs $16t \times 16t$)

| Benchmark / Tier | Plate Half-Width $W/t$ & Half-Height $H/t$ | Total Footprint | Purpose & Reference Alignment |
| :--- | :--- | :--- | :--- |
| `fracture_benchmarks.rs` (API TR 579-A cross-check) | $W = 4t$, $H = 4t$ | $8t \times 8t$ | Matches API TR 579-A surface-crack benchmark footprint |
| Tier 2 `vv10` (`tier2_plate_surface.rs`) | $W = 8t$, $H = 8t$ | $16t \times 16t$ | Eliminates lateral boundary stiffness/bending coupling for clean $p \approx 2$ Roache GCI |

---

## 7. Recorded Tier 0–3 Results (Part A — Live WARP3D 18.5.0 on Windows)

All live solves below executed natively on Windows with `warp3d.exe` (WARP3D 18.5.0) using cross-compiled `x86_64-pc-windows-gnu` test binaries.

### Tier 0 — Offline Contracts
- `crates/mesh/src/crack/tests.rs`: `legacy_generate_crack_mesh_is_bit_for_bit_preserved` and `uniform_plate_surface_refinement_and_invariants` (`k = 2, 3, 4`: `1,072 / 3,618 / 8,576` Hex20) passed.
- `crates/warp3d/tests/vv10/tier0_offline.rs`: 4/4 offline tests passed (`norm res tol 1.0000e-4` emission, Roache GCI solver, `RingExclusion::Auto` selector, Option 3 FAD math).

### Tier 1 — Sneddon Code Verification & Runner Calibration
- **`live_tier1_runner_forced_cutback_calibration` — PASSED (`0.46 s`):**
  - Detected `cutbacks = 3`, `nonconv = 7` on Step 14 under intentionally over-driven nonlinear increments.
- **`live_tier1_sneddon_code_verification` — PASSED (`6.05 s` total Tier 1):**
  - Domain truncation bias ($R/a = 30$ vs $40$): `0.00000%` ($< 0.02\%$).
  - Refinement $m = 4, 3, 2$ (`13,824 / 5,832 / 1,728` elements; `2.69 s / 1.16 s / 0.40 s`):
    - $K_J = [11.2015, 11.1396, 10.9636]\text{ MPa}\sqrt{\text{m}}$ (ring spreads `0.158% / 0.266% / 0.548%`)
    - $p = 1.9899$, $\text{GCI}_{21} = 0.8933\%$ ($\le 1.0\%$), $\text{AR} = 1.0056$
    - $K_{\text{extrap}} = 11.2815\text{ MPa}\sqrt{\text{m}}$ vs. analytical Sneddon $11.2838\text{ MPa}\sqrt{\text{m}}$ (error `0.0199%` $\le 0.5\%$).

### Tier 2 — 3D Surface-Crack Solution Verification ($16t \times 16t$)
- **Study 2A (Elastic Spatial GCI, $k = 4, 3, 2$) — PASSED:**
  - Mesh sizes: `8,576 / 3,618 / 1,072` Hex20 (`113,168 / 49,227 / 15,484` equations), runtimes `34.72 s / 9.07 s / 1.03 s`, `0` cutbacks/nonconv/warnings.
  - $K_J = [92.0529, 91.9282, 91.5760]\text{ MPa}\sqrt{\text{m}}$ (ring spreads `0.000% / 0.027% / 0.054%`; `RingExclusion::Auto` shadow deltas `0.0122% / 0.0209% / 0.0343%`).
  - $p = 1.9665$, $\text{GCI}_{21}(K_J) = 0.2227\%$, $\text{AR} = 1.0014$, $K_{\text{extrap}} = 92.2170\text{ MPa}\sqrt{\text{m}}$.
- **Study 2B (Temporal Step-Refinement GCI & Tolerance Floor, $k = 3$) — PASSED:**
  - $N = 100, 50, 25$ steps (`579.07 s / 162.62 s / 89.89 s`; `0` cutbacks/nonconv/warnings), evaluated at matching load Step `80, 40, 20`:
    - $J = [142,010.0583, 142,437.6621, 143,287.8304]\text{ J/m}^2$ ($K_J = [179.6633, 179.9335, 180.4697]\text{ MPa}\sqrt{\text{m}}$)
    - $p_t = 0.9915$, $\text{GCI}_t(J) = 0.3809\%$, $\text{AR} = 0.9970$, $J_{\text{extrap}} = 141,577.35\text{ J/m}^2$
    - `RingExclusion::Auto` shadow deltas: `0.2394% / 0.2368% / 0.2179%`
    - Option 3 ($K_{\text{mat}} = 100\text{ MPa}\sqrt{\text{m}}$): $K_{r,\text{allow}} = [0.51225, 0.51147, 0.50992]$, $\text{RF} = [0.79862, 0.79797, 0.79678]$.
  - Tolerance floor ($N = 50$ at `1e-4` rel / `1e-2%` vs `1e-6` rel / `1e-4%`, runtime `115.27 s`, `0` cutbacks/nonconv):
    - $J_{40}(\text{1e-4 rel}) = 142,400.1702\text{ J/m}^2$, $\lvert \Delta J \rvert = 37.4919\text{ J/m}^2$ ($\text{rel} = 2.632 \times 10^{-4} \le 10^{-3}$, and $8.77\%$ of $\lvert J_{80} - J_{40}\rvert = 427.6038\text{ J/m}^2 \le 10\%$).
- **Study 2C (EPFM Spatial GCI, $k = 4, 3, 2$, $N = 50$ steps, `threads = 4` cap) — PASSED:**
  - Runtimes: `623.18 s / 125.89 s / 42.43 s`, `0` cutbacks/nonconv/warnings.
  - $J = [144,277.1693, 142,437.6621, 136,274.4000]\text{ J/m}^2$ ($K_J = [181.0917, 179.9335, 175.9976]\text{ MPa}\sqrt{\text{m}}$).
  - $\text{GCI}_{21}(K_J) = 0.7679\%$ ($\le 1.0\%$, $p = 2.4799$, $\text{AR} = 1.0064$, $K_{J,\text{extrap}} = 182.2042\text{ MPa}\sqrt{\text{m}}$).
  - $\text{GCI}_{21}(J) = 1.5654\%$ ($p = 2.4408$, $\text{AR} = 1.0129$, $J_{\text{extrap}} = 146,083.93\text{ J/m}^2$).
  - Ring spreads: `2.571% / 2.322% / 2.649%`; `RingExclusion::Auto` shadow deltas: `0.5010% / 0.2368% / 0.7884%`.

### Tier 3 — Non-Validation Cross-Reference Status
- `crates/warp3d/tests/fracture_benchmarks.rs` benchmarks against API TR 579-A (May 2025) and Newman–Raju handbooks are **retained as non-validation cross-checks** only. They verify consistency with published analytical/empirical handbooks and do not substitute for Tier 4 experimental validation.

---

## 8. Pre-Registered Tier 4 Validation Protocol (`PENDING PART B DATA — NOT YET VALIDATED`)

> **Status:** **PENDING PART B DATA — NOT YET VALIDATED.** `tier4_validation.rs` will be implemented in Part B once experimental test data is provided.

1. **Reference Basis:** NASA/TM-2012-217456 Approach 1 (surface-crack fracture validation).
2. **Blinded Model Setup:** Build specimen geometry, boundary conditions, and measured stress–strain curves solely from physical specimen dimensions and tensile coupon data prior to comparing failure loads. No parameter tuning or fitting to experimental failure loads is permitted.
3. **Numerical Uncertainty ($u_{\text{num}}$):** Compute $\text{GCI}_{21}$ on the specific validation geometry ($k = 2, 3, 4$ or equivalent) before unblinding.
4. **Validation Metric (ASME V&V 10.1-2012):**
   $$E = S - D, \qquad u_{\text{val}} = \sqrt{u_{\text{num}}^2 + u_{\text{input}}^2 + u_D^2}$$
   Report $(E, u_{\text{val}})$ and $\lvert E \rvert / u_{\text{val}}$ across all test specimens without selective omission.
