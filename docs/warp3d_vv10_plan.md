# WARP3D 18.5.0 ASME V&V 10.1-2012 Verification & Validation Plan and Evidence Register

> **Scope & Status:** This document is the live ASME V&V 10.1-2012 plan and evidence register for FieldCraft's `fieldcraft-mesh` crack-tube mesher and `fieldcraft-warp3d` fracture/FFS pipeline against **WARP3D 18.5.0**.
> **Part A (Tiers 0–3)** and **Part B (Tier 4 physical validation against NASA/TM-2012-217456 Appendix A)** are **VALIDATED**.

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
| $p$ | Observed order of convergence (80-iteration strictly monotone bracketed bisection on $R(p) = r_{21}^p (r_{32}^p - 1)/(r_{21}^p - 1)$ in `gci.rs`, $p_{\max} = 20.0$, zero silent 2-grid fallback) | — |
| $\text{GCI}_{21}$ | Roache Grid Convergence Index ($F_s = 1.25$) between fine ($1$) and medium ($2$) grids | $\%$ |
| $\text{AR}$ | Asymptotic-range ratio $\text{GCI}_{32} / (r_{21}^p \, \text{GCI}_{21}) \approx 1.0$ | — |
| $\sigma_{YS}, L_r, K_r$ | Yield stress ($\sigma_{YS}$), reference-stress load ratio ($L_r = \sigma / \sigma_{\text{ref}}$), and Option 3 FAD toughness ratio ($K_r = K_{J,e} / K_{\text{mat}}$) | $\text{MPa}$, — |
| $K_{r,\text{allow}}, \text{RF}$ | Option 3 allowable toughness ratio $\sqrt{J_e / J_{\text{ep}}}$ and reserve factor ($\text{RF}$) | — |
| `RingExclusion::Auto` | Adaptive outer-plateau ring selector (`crates/warp3d/src/ffs.rs`) for $\ge 7$ concentric rings | — |
| $\text{CMOD}$ | Crack-mouth opening displacement $2 u_y(0, 0, 0)$ at the unconstrained quarter-symmetry crack-mouth corner node | $\text{m}$ (or $\text{mm}$) |
| $w^{\text{mod}}, w^{\text{exp}}$ | Model prediction ($\mu_m = w^{\text{mod}}$) and experimental scalar mean ($\mu_e = w^{\text{exp}}$) in ASME V&V 10.1-2012 §8.3 Approach 1 | $\text{m}$ (or $\text{mm}$) |
| $\Delta^{\text{mod}}, \Delta^{\text{exp}}$ | Pre-registered Approach 1 half-width uncertainty intervals ($\Delta = 3\sigma$, $\sigma = \Delta / 3$) | $\text{m}$ (or $\text{mm}$) |
| $A, M$ | Closed-form Normal CDF area metric $A = \int_{-\infty}^{\infty} \lvert F_{\text{mod}}(x) - F_{\text{exp}}(x) \rvert \, dx$ and normalized metric $M = A / \lvert w^{\text{exp}} \rvert$ | $\text{mm}$, $\%$ |

---

## 2. Model Hierarchy & Pipeline Scope

Verification and validation proceed across five hierarchical tiers, isolating mesher geometry, deck emission, solver numerics, and experimental scatter:

1. **Tier 0 — Offline Contract, Mesher & Formula Verification (`crates/warp3d/tests/vv10/tier0_offline.rs` & `tier4_validation.rs`):**
   - Bit-for-bit regression guard on legacy `generate_crack_mesh` (`legacy_generate_crack_mesh_is_bit_for_bit_preserved` in `crates/mesh/src/crack/tests.rs`) and uniform `PlateSurface` scaling (`uniform_plate_surface_refinement_and_invariants`: $134 k^3$ Hex20 for $k = 2, 3, 4$, shared physical ring radii, unconstrained `[0, 0, 0]`, hostile-parameter rejection).
   - Exact `ThreeGridGci` math against ASME V&V 10.1-2012 Table 2 and all 7 `GciError` variants (`tier0_gci_asme_vv10_table2_and_errors`).
   - Closed-form Normal CDF area metric against ASME V&V 10.1-2012 §8.3 and analytical identities (`tier0_approach1_area_metric_asme_vv10_and_identities`).
   - Engineering-to-engineering-plastic strain conversion (`eng_to_eng_plastic`) and CMOD / quarter-symmetry `2 * |R_y|` reaction extraction (`tier0_eng_to_eng_plastic_and_cmod_extractor`).
   - Uniform `PlateSurface` preflight and `norm res tol 1.0000e-4` `%`-unit deck emission checks (`tier0_uniform_plate_surface_preflight_and_deck`, `tier4_nasa_tm217456_preflight_curve_mesh_and_deck`).
2. **Tier 1 — Analytical Code Verification (`crates/warp3d/tests/vv10/tier1_sneddon.rs`):**
   - **Forced-cutback runner calibration:** Intentionally under-resolved nonlinear steps to calibrate `Warp3dRunTelemetry` cutback and non-convergence detection.
   - **Sneddon penny-shaped crack:** Embedded circular crack ($a = 0.01\text{ m}$, $E = 200\text{ GPa}$, $\nu = 0.30$, crack-face pressure $100\text{ MPa}$, `Hex8`/`Wedge6` `l3disop`) in an infinite elastic body ($R/a = 30$ vs $40$ domain-truncation bias check, followed by $m = 2, 3, 4$ spatial GCI on $K_J$ against closed-form $K_I = (2/\pi)\sigma\sqrt{\pi a}$).
3. **Tier 2 — Solution Verification on 3D Surface-Crack Benchmark (`crates/warp3d/tests/vv10/tier2_plate_surface.rs`):**
   - **Study 2A (Elastic spatial GCI):** $k = 2, 3, 4$ ($1,072 / 3,618 / 8,576$ Hex20) under linear-elastic remote tension $\sigma_m = \sigma_{YS} = 413.685\text{ MPa}$ on `PlateSurface` ($W_{\text{half}} = 8t, H_{\text{half}} = 8t$, $a/t = 0.40$, $a/c = 0.25$).
   - **Study 2B (Temporal step-refinement GCI & tolerance floor):** Fixed $k = 3$ ($3,618$ Hex20) ramped to $1.25\,\sigma_{YS} = 517.106\text{ MPa}$ across $N = 25, 50, 100$ equal steps (`increment_interval = 1, 2, 4`), evaluated at matching anchor $\sigma_m / \sigma_{YS} = 1.00$ (Steps `20, 40, 80`), plus $N = 50$ iterative-tolerance floor check (`1e-4` vs `1e-6` relative force residual).
   - **Study 2C (EPFM spatial GCI):** $k = 2, 3, 4$ ($1,072 / 3,618 / 8,576$ Hex20) under incremental $J_2$ (`mises`) plasticity at $\sigma_m = \sigma_{YS} = 413.685\text{ MPa}$ ($\sigma_m / \sigma_{YS} = 1.00$) over `N_SPATIAL_STEPS = 40` uniform steps (`nlgeom = false`, `nl.tolerances.force = 1.0e-4`).
4. **Tier 3 — Cross-Reference / Literature Benchmark Classification:**
   - Existing `fracture_benchmarks.rs` comparisons against published API TR 579-A (May 2025, FEACrack + WARP3D) and Newman–Raju handbooks. **Explicitly classified as Non-Validation Cross-Code / Handbook Parity** under ASME V&V 10.1-2012 (published handbooks and same-solver cross-checks are not physical experiments).
5. **Tier 4 — Physical Validation (`crates/warp3d/tests/vv10/tier4_validation.rs`, Part B):**
   - Strict ASME V&V 10.1-2012 §8.3 Approach 1 physical validation on scalar pre-tearing CMOD at `Force = 240.3 kN` (`CMOD_exp = 0.10312 mm`) for the NASA/TM-2012-217456 Appendix A 2219-T8 aluminum surface-cracked tension (SCT) plate.

---

## 3. PIRT & System Response Quantity (SRQ) Register

| Tier / Study | Primary SRQ | Secondary SRQs | Target / Gate |
| :--- | :--- | :--- | :--- |
| Tier 0 | Unit / formula invariants | Deck `norm res tol`, `ThreeGridGci`, Approach 1 CDF, `eng_to_eng_plastic`, CMOD extractor | 100% deterministic pass on trunk (`< 5 s`) |
| Tier 1 (Calib) | Cutback & non-conv counts | Telemetry parser accuracy | `cutbacks >= 1`, `nonconv >= 1` |
| Tier 1 (Sneddon) | $K_J$ (mid-front, $s \approx 0.5$) | $\text{GCI}_{21}(K_J)$, $p$, truncation bias ($R/a=30$ vs $40$) | $\text{GCI}_{21} \le 1.0\%$, $\lvert K_{\text{extrap}} - K_{\text{exact}} \rvert \le 0.5\%$, bias $< 0.02\%$ |
| Tier 2 (2A Elastic) | $K_J(\phi = 90^\circ)$ | $\text{GCI}_{21}(K_J)$, $p$, `Auto` shadow delta | $\text{GCI}_{21}(K_J) \le 1.0\%$, $0$ cutbacks/nonconv |
| Tier 2 (2B Temporal) | $J(\phi = 90^\circ)$ at matching load | $\text{GCI}_{t}(J)$, $p_t$, Option 3 $K_{r,\text{allow}}$ / $\text{RF}$, tolerance floor | $\text{GCI}_t(J) \le 1.0\%$, $\text{rel\_iter\_err} \le 10^{-3}$ & $\le 0.10 \lvert J_{80} - J_{40}\rvert$ |
| Tier 2 (2C EPFM) | $K_J(\phi = 90^\circ)$ & $J(\phi = 90^\circ)$ | $\text{GCI}_{21}(K_J)$, $\text{GCI}_{21}(J)$, $p$, ring spread | $\text{GCI}_{21}(K_J) \le 1.0\%$ (or verified `NoiseFloorDominated` with $\le 0.5\%$ spread & tol check $\le 10^{-3}$), $0$ cutbacks/nonconv |
| Tier 4 (Part B) | Scalar pre-tearing $\text{CMOD} = 2 u_y(0, 0, 0)$ at `240.3 kN` | Elastic `k = 3` vs `k = 4` CMOD delta, `2 * \|R_y\|` equilibrium, `30–150 kN` secant stiffness (non-gating), Approach 1 $A, M$ | $M \le 10\%$ ($\Delta^{\text{exp}} = 3.0\%$, $\Delta^{\text{mod}} = 4.5\%$), `2 * \|R_y\|` error $\le 10^{-4}$, $0$ cutbacks/nonconv (conditional `k = 4` EPFM if $M > 7\%$) |

---

## 4. Uncertainty Ledger

- **Iterative convergence tolerance units (`%` vs ratio):** WARP3D's `convergence test norm res tol <val>` interprets `<val>` as a **percentage** (`ratio * 100`). Setting `nl.tolerances.force = 1.0e-4` writes `norm res tol 1.0000e-4` ($10^{-4}\% = 10^{-6}$ relative force residual), which is used for all primary Tier 2 and Tier 4 EPFM solves. Tolerance-floor checks in Study 2B use `1.0e-2` ($10^{-4}$ relative residual).
- **WARP3D stdout $J$ precision:** WARP3D prints $J$ values to 4 significant digits in standard output ($\sim 5 \times 10^{-4}$ relative quantization). Accordingly, Study 2B bounds iterative tolerance error by both `rel_iter_err <= 1.0e-3` and `iter_err <= 0.10 * |J_80 - J_40|`.
- **Discretization uncertainty ($u_{\text{num}}$):** Quantified via Roache 3-grid $\text{GCI}_{21}$ ($F_s = 1.25$) for spatial ($k = 2, 3, 4$) and temporal ($N = 25, 50, 100$) refinements, verifying asymptotic range $\text{AR} \approx 1.0$, plus Tier 4 linear-elastic `k = 3` vs `k = 4` CMOD discretization check.
- **Tier 4 Approach 1 SME intervals ($\Delta = 3\sigma$):** $\Delta^{\text{exp}} = 3.0\% \times w^{\text{exp}}$ (clip-gauge measurement and specimen tolerance allowance) and $\Delta^{\text{mod}} = 4.5\% \times w^{\text{mod}}$ (constitutive/discretization/idealization SME allowance), with $\sigma = \Delta / 3$ in `approach1_area_metric`.
- **Peak RSS telemetry (`VmHWM`):** Linux/WSL2 hosts sample `/proc/<pid>/status` (`VmHWM`) into `peak_rss_kib: Option<u64>` via `parse_proc_status_vmhwm_kib`. Native Windows runs report `peak_rss_kib: None` cleanly without dead-code warnings or panics. Grid 1 ($k = 4$) runs cap `threads = Some(4)` to keep memory well under 5 GB.

---

## 5. Defect-Isolation Matrix

| Failure Signature | Isolated Component | Diagnostic Check |
| :--- | :--- | :--- |
| Wrong element count, degenerate Jacobian, non-shared ring radii | `fieldcraft-mesh` (`crates/mesh/src/crack/`) | `cargo test -p fieldcraft-mesh --lib crack` |
| Missing `norm res tol`, wrong node/BC sets, tied/untied mismatch | `fieldcraft-warp3d` deck writer | `cargo test -p fieldcraft-warp3d --test vv10 tier0_offline` |
| WSL2 pipe hang, missed cutback/non-conv line, `VmHWM` parse error | `crates/warp3d/src/runner.rs` | `cargo test -p fieldcraft-warp3d --lib runner` & `live_tier1_runner_forced_cutback_calibration` |
| Analytical $K_I$ mismatch, domain truncation bias, spatial $p \ne 2$ | `warp3d.exe` + Sneddon deck / domain integration | `live_tier1_sneddon_code_verification` |
| EPFM radial ring drift or coarse-step $\beta$ inflation | Incremental $J_2$ plasticity stepping / ring selection | Studies 2B & 2C + `RingExclusion::Auto` shadow comparison |
| Constitutive conversion, `2 * \|R_y\|` equilibrium, or pre-tearing CMOD $M > 10\%$ | `tier4_validation.rs` (`eng_to_eng_plastic`, `extract_cmod_and_reaction`, `approach1_area_metric`) | `tier4_nasa_tm217456_preflight_curve_mesh_and_deck` & `live_tier4_nasa_tm217456_cmod_validation` |

---

## 6. Geometry Split Table

| Benchmark / Tier | Quarter-Symmetry Half-Width $W/2$ & Half-Height $H/2$ | Full Plate Footprint | Purpose & Reference Alignment |
| :--- | :--- | :--- | :--- |
| `fracture_benchmarks.rs` (Tier 3 API TR 579-A cross-check) | `width = 16t`, `height = 16t` | $32t \times 32t$ | Matches API TR 579-A Benchmark 1 far-field plate footprint |
| Tier 2 `vv10` (`tier2_plate_surface.rs`) | `width = 8t`, `height = 8t` | $16t \times 16t$ | Compact $8t \times 8t$ quarter-symmetry domain ($a/t = 0.40, a/c = 0.25$) for clean $p \approx 2$ Roache GCI within workstation RAM/runtime limits |
| Tier 4 `vv10` (`tier4_validation.rs`, NASA/TM-2012-217456) | `width = 44.41 mm`, `height = 88.90 mm` ($t = 9.50\text{ mm}$) | $88.82\text{ mm} \times 177.80\text{ mm}$ | Exact NASA/TM-2012-217456 Appendix A 2219-T8 SCT specimen ($a = 6.17\text{ mm}$, $c = 6.35\text{ mm}$) |

---

## 7. Recorded Results (Tiers 0–4 — Live WARP3D 18.5.0 on Windows)

All live solves below executed natively on Windows with `warp3d.exe` (WARP3D 18.5.0) using cross-compiled `x86_64-pc-windows-gnu` test binaries.

### Tier 0 — Offline Contracts
- `crates/mesh/src/crack/tests.rs`: `legacy_generate_crack_mesh_is_bit_for_bit_preserved` and `uniform_plate_surface_refinement_and_invariants` (`k = 2, 3, 4`: `1,072 / 3,618 / 8,576` Hex20) passed.
- `crates/warp3d/tests/vv10/tier0_offline.rs`: 4/4 offline tests passed (`tier0_gci_asme_vv10_table2_and_errors`, `tier0_approach1_area_metric_asme_vv10_and_identities`, `tier0_eng_to_eng_plastic_and_cmod_extractor`, `tier0_uniform_plate_surface_preflight_and_deck`).
- `crates/warp3d/tests/vv10/tier4_validation.rs`: `tier4_nasa_tm217456_preflight_curve_mesh_and_deck` passed (17-point Lab-1 conversion, `3,618` Hex20 `k = 3` mesh, `[0, 0, 0]` corner node, `norm res tol 1.0000e-4`).

### Tier 1 — Sneddon Code Verification & Runner Calibration
- **`live_tier1_runner_forced_cutback_calibration` — PASSED (`0.46 s`):**
  - Detected `cutbacks = 3`, `nonconv = 7` on Step 14 under intentionally over-driven nonlinear increments.
- **`live_tier1_sneddon_code_verification` — PASSED (`6.05 s` total Tier 1):**
  - Domain truncation bias ($R/a = 30$ vs $40$): `0.00000%` ($< 0.02\%$).
  - Refinement $m = 4, 3, 2$ (`13,824 / 5,832 / 1,728` elements; `2.69 s / 1.16 s / 0.40 s`):
    - $K_J = [11.2015, 11.1396, 10.9636]\text{ MPa}\sqrt{\text{m}}$ (ring spreads `0.158% / 0.266% / 0.548%`)
    - $p = 1.9899$, $\text{GCI}_{21} = 0.8933\%$ ($\le 1.0\%$), $\text{AR} = 1.0056$
    - $K_{\text{extrap}} = 11.2815\text{ MPa}\sqrt{\text{m}}$ vs. analytical Sneddon $11.2838\text{ MPa}\sqrt{\text{m}}$ (error `0.0199%` $\le 0.5\%$).

### Tier 2 — 3D Surface-Crack Solution Verification (Quarter-Symmetry $8t \times 8t$, Full Plate $16t \times 16t$)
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
- **Study 2C (EPFM Spatial GCI, $k = 4, 3, 2$, `N_SPATIAL_STEPS = 40` at $\sigma_m = \sigma_{YS} = 413.685\text{ MPa}$, `threads = 4` cap on $k = 4$) — PASSED:**
  - Runtimes: `623.18 s / 125.89 s / 42.43 s`, `0` cutbacks/nonconv/warnings.
  - $J = [144,277.1693, 142,437.6621, 136,274.4000]\text{ J/m}^2$ ($K_J = [181.0917, 179.9335, 175.9976]\text{ MPa}\sqrt{\text{m}}$).
  - $\text{GCI}_{21}(K_J) = 0.7679\%$ ($\le 1.0\%$, $p = 2.4799$, $\text{AR} = 1.0064$, $K_{J,\text{extrap}} = 182.2042\text{ MPa}\sqrt{\text{m}}$).
  - $\text{GCI}_{21}(J) = 1.5654\%$ ($p = 2.4408$, $\text{AR} = 1.0129$, $J_{\text{extrap}} = 146,083.93\text{ J/m}^2$).
  - Ring spreads: `2.571% / 2.322% / 2.649%`; `RingExclusion::Auto` shadow deltas: `0.5010% / 0.2368% / 0.7884%`.

### Tier 3 — Non-Validation Cross-Reference Status
- `crates/warp3d/tests/fracture_benchmarks.rs` benchmarks against API TR 579-A (May 2025, FEACrack + WARP3D) and Newman–Raju handbooks are **retained as non-validation cross-checks** only. They verify consistency with published analytical/empirical handbooks and do not substitute for Tier 4 experimental validation.

### Tier 4 — Physical Validation (Part B — Live WARP3D 18.5.0 on Windows, `141.37 s` total)
- **`live_tier4_nasa_tm217456_cmod_validation` — PASSED:**
  - **Linear-elastic `k = 3` vs `k = 4` CMOD discretization check (`240.3 kN`):**
    - `k = 3` (`3,618` Hex20, `17,011` nodes, `49,227` eqs, `threads = 8`, `3.34 s`, `0` cutbacks/nonconv): $\text{CMOD} = 0.087823\text{ mm}$ (`stiffness = 2,736.2 kN/mm`).
    - `k = 4` (`8,576` Hex20, `38,769` nodes, `113,168` eqs, `threads = 4`, `13.36 s`, `0` cutbacks/nonconv): $\text{CMOD} = 0.087837\text{ mm}$.
    - Relative discretization delta: `0.0157%`.
  - **Primary Grid 2 (`k = 3`, `3,618` Hex20) EPFM validation (`40` steps, `nlgeom = false`, `norm res tol 1.0000e-4`):**
    - Runtime: `117.20 s` (`threads = 8`, `0` cutbacks, `0` nonconv, `0` warnings).
    - Equilibrium check at corner node `8282` (`[0, 0, 0]`): $2\lvert R_y \rvert = 240.3000\text{ kN}$ vs `240.3 kN` (`rel_err = 1.359e-7 <= 1e-4`).
    - Non-gating `30–150 kN` secant stiffness (Frames `5` to `25`): `2,666.3 kN/mm` vs NASA/TM-2012-217456 §4.1 `2,676.0 kN/mm ± 2.5%` (`diff = -0.36%`).
    - Scalar pre-tearing CMOD at `240.3 kN`: $w^{\text{mod}} = 0.09783\text{ mm}$ vs $w^{\text{exp}} = 0.10312\text{ mm}$ (`diff = -5.128%`; NASA/TM-2012-217456 Table A2, p. 74).
    - Pre-registered Approach 1 Normal CDF area metric:
      - $\Delta^{\text{mod}} = 0.00440\text{ mm}$ ($\sigma_m = 0.001467\text{ mm}$), $\Delta^{\text{exp}} = 0.00309\text{ mm}$ ($\sigma_e = 0.001031\text{ mm}$).
      - $A = 0.005288\text{ mm}$, **$M = 5.1280\%$** ($\le 10.0\%$ gate; $\le 7.0\%$ threshold so conditional `k = 4` EPFM was not triggered).

---

## 8. Tier 4 Physical Validation Protocol (`VALIDATED`)

> **Status:** **VALIDATED** against **NASA/TM-2012-217456** (*Analytical Round Robin for Elastic-Plastic Analysis of Surface Cracked Plates: Phase I Results*, D.N. Wells & P.A. Allen, March 2012, Appendix A pp. 71–74).

1. **Reference Specimen & Geometry (`PlateSurface`, Fig. 1 p. 71 & Fig. 3 p. 72):** 2219-T8 aluminum surface-cracked tension (SCT) plate mapped to quarter-symmetry `PlateSurface` (`t = 0.00950 m`, `width = Some(0.04441)` m, `height = Some(0.08890)` m, `a = 0.00617 m`, `c = Some(0.00635)` m, `tube_radius_ratio = 0.15`, `TipConnectivity::Untied`, `MidsidePosition::Midpoint`), meshed via `generate_uniform_crack_mesh(&params, 3)` (`3,618` Hex20).
2. **Constitutive & Kinematic Pair (Appendix A p. 71, Table A2 p. 74, §4.3.5 p. 47, §6 pp. 69–70):** $E = 74.46\text{ GPa}$, $\nu = 0.33$, verbatim 17-point Lab-1 WARP3D engineering `(strain, stress)` table converted via `eng_to_eng_plastic` and paired with `nlgeom = false` (`40` uniform `NonlinearStatic` steps, `nl.tolerances.force = 1.0e-4` -> `1e-6` relative residual).
3. **BCs, Load & Gauge (Table 3 p. 31, Fig. 2 p. 9):** Uniform remote traction `Load::Pressure` on `load_end` ($\sigma_{\text{remote}} = 240.3\text{ kN} / (0.08882 \times 0.00950)$), `y_gauge = 0.0` ($\text{CMOD} = 2 u_y(0, 0, 0)$), and full-plate axial equilibrium $F_{\text{full}} = 2 \lvert R_y \rvert$ verified within `1e-4`.
4. **Locked Scalar SRQ & Approach 1 Gate (ASME V&V 10.1-2012 §8.3, Eqs. 1, 13–14):** Strictly pre-tearing CMOD at `Force = 240.3 kN` ($\text{CMOD}_{\text{exp}} = 0.10312\text{ mm}$, Table A2 p. 74; `252.0 kN` tearing-initiation point excluded per stationary-crack scope), with pre-registered $\Delta = 3\sigma$ intervals ($\Delta^{\text{exp}} = 3.0\% \times w^{\text{exp}}$, $\Delta^{\text{mod}} = 4.5\% \times w^{\text{mod}}$), closed-form Normal CDF area metric $A$, and acceptance gate $M = A / \lvert w^{\text{exp}} \rvert \le 10\%$.
