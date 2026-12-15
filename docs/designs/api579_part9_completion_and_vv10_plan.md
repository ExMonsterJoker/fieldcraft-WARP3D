# API 579-1 Part 9 Completion & ASME V&V 10-2019 Master Plan

**Repository:** `ExMonsterJoker/fieldcraft-WARP3D` (branch `warp3d/develop`, baseline commit `08f4721`)

**Milestone Scope (Waves A–C):** End-to-End Stationary Flaw & Leak-Before-Break (LBB) Assessment under **API 579-1 / ASME FFS-1 (December 2021)** Part 9, backed by four-pillar **ASME V&V 10-2019** verification and validation. Multi-flaw interaction (Sec. 9.3.6) and subcritical crack growth / remaining life (Sec. 9.5.1) are scoped to **Wave D** to prevent schema churn while keeping Waves A–C shippable.

## 1. Locked Architecture Decisions

1. **Dual-RHS Stiffness Reuse (`crates/solver/src/analysis.rs`):** `static_on()` already factors `kff` once via `factor_raw(&kff, limits)` into `chol: Factor`. Wave B adds a `solve_static_split_rhs()` helper to back-substitute primary mechanical + crack-face pressure loads ($F_P$) and secondary thermal + equilibrated residual loads ($F_{SR}$) against one factored $K_{ff}$.
2. **Transient Shock Chilling in Wave B:** `solve_heat()` (`crates/solver/src/heat.rs:1021`) already supports transient `HeatTransfer` (`times`, `frames`). Wave B includes a time-slice thermal snapshot bridge into `Static` / `NonlinearStatic` for auto-refrigeration / thermal shock assessments.
3. **API 579-1 (2021) Standard Scope:** `crates/ffs_part9` strictly tracks API 579-1 (Level 2 + Level 3 Methods A–E, Annex 9H $\Delta T_0 = T/10$, Annex 9I front integration). `ConstraintConfig` is modeled as an extensible enum (`Api579Annex9H { ... }`) so optional BS 7910 / R6 variants can be added later without breaking changes.
4. **Dual-Mode Surface-Flaw $L_r$ in Wave C:** Combine locking-free Riks arc-length EPP collapse (for through-wall flaws and gross plastic collapse) with **Annex 9G.4 / API TR 579-A $J$-inferred $\sigma_{\text{ref}}$** (for shallow part-through surface cracks in thick shells and nozzles).
5. **RFC 0002 & Non-Circular V&V Compliance:** Enforce procedural meshes, $r_{\text{tube}} < R_{\text{front}}$ crack-tube invariants, and zero circular "FieldCraft vs. WARP3D" checks.
6. **Crack-Face Thermal Boundary Default:** Default interior crack faces to adiabatic (insulated) with an explicit opt-in fluid-convection flag and a logged warning when thermal BCs are applied to an ID-cracked wall without explicit crack-face configuration.

## 2. Current Baseline (`08f4721`) & Corrected Part 9 Coverage Matrix

### Thermal & Heat Boundary Condition Status
- **Works today for FFS:** Prescribed nodal temperature loads (`Load::Temperature`) in `Procedure::Static` and small-strain `Procedure::NonlinearStatic` (`nonlinear_geometry: false`, isotropic thermal expansion), including spatially varying fields, combined thermal + crack-face pressure, and chained steps carrying `prev_temps` (`crates/solver/src/nonlinear.rs:3201`). `InitialField::Temperature` is permitted in `Procedure::Static`.
- **Blocked today in `classify_native_fracture_step()` (`crates/engine/src/native_fracture.rs:72`):**
  - Heat-transfer boundary conditions (`BoundaryCondition::Temperature`, `crates/model/src/bcs.rs:654`) and heat-transfer loads (`Load::SurfaceFlux`, `Load::Convection`, `Load::Radiation`, `Load::HeatSource`, `crates/model/src/loads.rs:245`), gated by `step_has_non_structural_thermal()` (`L911`) even though `crates/solver/src/nonlinear.rs:1483` (`temperatures()`) already solves conduction via `crate::heat::temperatures_at()`.
  - `Procedure::CoupledTemperatureDisplacement` (`L73–75`), even though `static_on()` (`crates/solver/src/analysis.rs:644`) already solves it and populates `StaticResult::thermal_state`.
  - `InitialField::Temperature` in `NonlinearStatic`, `FiniteStrain` with thermal loads in `continues_from`, orthotropic thermal expansion with active thermal loading, and `Plastic::JohnsonCook` in `NonlinearStatic`.

### Corrected Part 9 Coverage Matrix (API 579-1 / ASME FFS-1 2021)

| Code Section / Annex | Official 2021 Scope | Status at `08f4721` | Target Wave & Architectural Strategy |
| :--- | :--- | :--- | :--- |
| **Sec. 9.3.6** | Flaw Characterization, Interaction & Recategorization (ASME XI-aligned) | Not implemented | **Wave D:** Multi-flaw proximity/recategorization pre-processor before mesh generation. |
| **Sec. 9.4.3** | Level 2 FAD, Primary/Secondary $\Phi(L_r, L_r^{SR})$, Mixed-Mode $K_{\text{eff}}$ | Mode I primary only | **Waves A–B:** Non-singular $\Phi(L_r, L_r^{SR})$, mixed-mode $K_{\text{eff}}$, dual-RHS elastic split. |
| **Sec. 9.4.4** | Level 3 Methods A (PSFs), B (Mat. FAD), C (FEA $J$-FAD), D (Tearing), E (Alt.) | Partial (no A, D) | **Waves A & C:** Method A PSFs, Method D multi-$\Delta a$ tearing locus, Method C $J$-FAD (no $\Phi$). |
| **Sec. 9.5.1** | Remaining Life — Subcritical Crack Growth (Fatigue / SCC) | Not implemented | **Wave D:** Paris-law integration (Annex 9F Table 9F.5 / ASME VIII-3) over cyclic $\Delta K$. |
| **Sec. 9.5.2 & 9E** | Leak-Before-Break & Crack Opening Areas (COA) | Not implemented | **Wave C:** 1D ID/mid-wall/OD line-integral COA ($\text{m}^2$) with closure guard & leak-rate hook. |
| **Annex 9A** | Technical Basis & Validation | Reference only | **Waves A–C:** Four-pillar ASME V&V 10-2019 (PIRT + Code + Roache GCI + Experimental). |
| **Annex 9B** | Compendium of $K_I$ Solutions | Replaced by 3D FEA | **Baseline + Guard:** Direct 3D FEA enforcing $r_{\text{tube}} < R_{\text{front}}$ crack-tube invariant. |
| **Annex 9C** | Compendium of Reference Stress ($\sigma_{\text{ref}}$) | Manual entry only | **Wave C:** Locking-free arc-length EPP limit-load + Annex 9G.4 $J$-inferred $\sigma_{\text{ref}}$. |
| **Annex 9D** | Residual Stresses in FFS (Weld Profiles, Heat Input, PWHT) | Solver `InitialField` ready | **Wave B:** 9D generator ($+69\text{ MPa}$ elevation, heat input $Q$, PWHT 20%–30%) + Step-0 equilibrium. |
| **Annex 9F** | Material Properties (CVN, Exemption Curves, Master Curve, Upper Shelf, $J$-$R$) | `KMat` / `JIc` only | **Wave A:** Eq. 9F.46 CVN-to-$T_0$ ($\sigma_{ys}$, $\text{USE}$), UCS-66 A–D, E1921 Master Curve, 9F.4.4 US caps, $J$-$R$. |
| **Annex 9G** | Stress Analysis for Crack-Like Flaws (Thermal, Linearization, 9G.4 $J$-FAD) | Partial | **Waves B–C:** Unblock heat BCs & `CoupledTemperatureDisplacement`; add transient bridge & 9G.4. |
| **Annex 9H** | Constraint Effects for Surface Flaws in Carbon & Low-Alloy Steel | $T_{11}, T_{33}$ output ready | **Wave A:** `Api579Annex9H` ($\Delta T_0 = T/10$ for $T<0$, $T_{\min}$ cap, no double far-field shift). |
| **Annex 9I** | Alternative Estimate of Mode I SIFs (Crack-Front Integration for Level 2 $K_I$) | Not implemented | **Wave A:** Para. 9I.1.3 crack-front SIF integration over arc-length $s$ (gated off for Level 3 $J$). |
| **Annex 9J** | Determination of MAT Using a Level 2 Fracture Mechanics Approach | Not implemented | **Wave A:** MAT & MPT pressure-sweep wrapper with $\sigma_{ys}(T)$ and Para. 9J.2.1 reference flaw. |

## 3. Zero-Rework Execution Plan (Waves A–C + Wave D Horizon)

Grouping work by crate boundary ensures `ToughnessInput`, `FadConfig`, `FfsAssessmentInput`, `FfsReport`, `cmd/ffs.rs`, `ui-egui/src/ffs_panel.rs`, and `native_fracture.rs` are each modified once per architectural layer.

### Wave A — Unified `crates/ffs_part9` Engine (9F + 9H + 9I + 9J + $\Phi$ + Mixed-Mode + Method A) — **Landed (PR A1 + PR A2)**
> **Status:** Wave A landed per [wave-a-ffs-part9-design.md](./wave-a-ffs-part9-design.md). Multi-point CVN `tanh` regression, Level 3 Method D (`JRCurve` + `tearing_steps`), and `StationProfile` split fields (`k_i_primary`/`k_i_secondary`) are deferred to PR A1b / Wave B–C.
**Target crates:** `crates/ffs_part9` (zero workspace deps, `libm`, `wasm32`-clean), `crates/engine/src/cmd/ffs.rs`, `crates/engine/src/cmd/ffs_mat.rs`, `crates/ui-egui/src/ffs_panel.rs`.

1. **Finalize `ToughnessInput` (`crates/ffs_part9/src/toughness.rs`):**
   - Retain `KMat` and `JIc`.
   - Add `CvnToMasterCurve { t_27j, yield_strength, use_energy, subsize_width_mm, temp, prob, b_eff }` (Eq. 9F.46 with $\sigma_{ys}$ and $\text{USE}$, plus optional Eq. 9F.13/9F.5 hyperbolic tangent CVN fitter).
   - Add `MasterCurve { t0, temp, prob, b_eff }` preserving the $20\text{ MPa}\sqrt{\text{m}}$ lower-shelf floor and emitting ASTM E1921 validity warnings outside $-50\text{ }^\circ\text{C} \le T - T_0 \le +50\text{ }^\circ\text{C}$.
   - Add `AsmeExemption` accepting either direct $T_{\text{ref}}$ or UCS-66 Curve Groups A–D + governing thickness $t_g$.
   - Require `UpperShelfCap` (Annex 9F.4.4: `Fixed` defaulting to $220\text{ MPa}\sqrt{\text{m}}$, `RolfeNovak`, or `WallinJ1mm` median / 5% lower bound) to prevent unbounded exponential growth at elevated temperatures.
   - Add `JRCurve` with ASTM E1820 blunting-line construction, $0.15\text{ mm} / 1.5\text{ mm}$ exclusion lines, and $\Delta a_{\max}$ validity bounds.
2. **Finalize `StationProfile`, `FadConfig`, and `FfsAssessmentInput`:**
   - Extend `StationProfile` with `arc_length_s`, `k_i_primary`, `k_i_secondary`, `k_ii_primary`, `k_iii_primary`, `t_11_primary`, `t_11_secondary`, and diagnostic `t_33_mean`.
   - Implement non-singular $\Phi(L_r, L_r^{SR})$ per API 579-1 Section 9.4.3 (capped at $\Phi = 1.0$ for $K_I^{SR} \le 0$, with elastic follow-up recategorization into primary stress).
   - Compute coplanar mixed-mode $K_{\text{eff}} = \sqrt{K_I^2 + K_{II}^2 + K_{III}^2 / (1 - \nu)}$ per Sec. 9.4.3 and flag nonzero shear modes.
   - Model `ConstraintConfig` as an extensible enum starting with `Api579Annex9H` ($\Delta T_0 = T/10$ for $T < 0$ only, $T_{\min}$ cap, no second far-field adjustment on FEA $T_{11}$).
   - Add `Annex9IConfig` crack-front SIF integration (explicitly rejecting Level 3 Method C $J$-integral pairings).
   - Rename PSF config to `method_a_psf` (Level 3 Method A) and add `tearing_steps: Option<Vec<TearingIncrement>>` for Level 3 Method D tangency checks.
3. **Add Annex 9J MAT & MPT Sweep (`crates/ffs_part9/src/mat.rs`):**
   - Wrap `evaluate()` to accept temperature-dependent $\sigma_{ys}(T)$, default Para. 9J.2.1 reference flaws, and pressure-fraction sweeps so MAT and MPT curves inherit 9F, 9H, 9I, and $\Phi$ automatically.
4. **Single Engine/UI Pass & Wave A V&V 10 Gate (Same PR):**
   - Update `parse_fad_config()`, `ffs_csv_table()`, and `ui-egui/src/ffs_panel.rs` (including MAT/MPT chart tab).
   - **Code Verification:** Match API 579-2 / PTB-14 (2023) Part 9 examples, Blanks (ASME PVP2025-151832: $-10.5\text{ MPa} \to -1.1\text{ }^\circ\text{C}$), Eq. 9F.46, US caps, 9I, 9J MAT/MPT, and $\Phi(K_I^P \to 0)$ limits within $< 0.5\%$.
   - **Experimental Validation:** Reproduce 5%/50%/95% scatter and 12.5–100 mm size scaling on the Euro Fracture Toughness Dataset.

### Wave B — Thermal/Heat BCs, Transient Bridge, Dual-RHS Split & Annex 9D Weld Residual Stress
**Target crates:** `crates/solver/src/analysis.rs`, `crates/engine/src/native_fracture.rs`, `crates/engine/src/ffs.rs`, `crates/engine/src/cmd/initial.rs`, `crates/fracture_engine`.

1. **Unblock Heat BCs & Add Transient Thermal-Snapshot Chaining (`native_fracture.rs`):**
   - Permit `Procedure::CoupledTemperatureDisplacement` and heat-transfer BCs/loads (`BoundaryCondition::Temperature`, `Convection`, `SurfaceFlux`, `Radiation`, `HeatSource`) in small-strain `NonlinearStatic`.
   - Add a transient shock-chilling bridge passing time-slice temperature fields $T(\mathbf{x}, t_k)$ from transient `HeatTransfer` (`heat::solve_heat`) into `Static` / `NonlinearStatic` fracture steps.
   - Unblock `InitialField::Temperature` and `prev_temps` continuity across chained small-strain `NonlinearStatic` steps for non-proportional loading (e.g., thermal/residual before pressure).
   - Log and validate `reference_temperature` explicitly (preventing silent $0\text{ }^\circ\text{C}$ vs. $20\text{ }^\circ\text{C}$ thermal strain offsets), default crack faces to adiabatic with an opt-in convection flag + ID-crack warning, and refuse spatially varying $E(T)$ or bimaterial interfaces until $I_{\text{mat}}$ is implemented.
2. **Exact Dual-RHS Primary/Secondary Decomposition (`crates/solver/src/analysis.rs` → `crates/engine/src/ffs.rs`):**
   - Add `solve_static_split_rhs()` reusing one factored `chol: Factor` across $F_P$ (primary mechanical + crack-face pressure) and $F_{SR}$ (secondary thermal + equilibrated residual) for linear-elastic Level 2 and Level 3 Method A/B FADs.
   - Reserve combined sequential elastic-plastic $J$ (`Lei 2005`) strictly for $\Phi$-free Level 3 Method C evaluations.
3. **Annex 9D Weld Residual Stress Generator (`crates/engine/src/cmd/initial.rs`):**
   - Implement `model.initial_field.weld_residual` for plate butt, pipe girth (heat-input-dependent $Q$), and pipe seam welds, including Annex 9D.3.3 elevated yield ($+69\text{ MPa}$ when actual yield is unknown) and uniform 20%–30% yield PWHT profiles, paired with an automatic Step-0 zero-external-load equilibrium pass before $K/J$ extraction.
4. **Wave B V&V 10 Gate (Same PR):**
   - **Code Verification (Procedural `Hex20`, `--release`, $r_{\text{tube}} < R_{\text{front}}$):** Steady and transient thermoelastic plates/cylinders ($J$ vs. $J(K)$ $< 2\%$, outer-ring spread $< 1\%$, dual-RHS superposition $K_{\text{total}} = K_P + K_{SR}$), Step-0 equilibrium ($\|\mathbf{R}\|_\infty / \|\mathbf{F}\| < 10^{-8}$), self-equilibrium on axial girth-weld profiles only, and $J_7/J_8$ ring spread $< 2\%$ across rings 2–5.
   - **Calculation Verification:** 3-mesh refinement ($r \ge 1.3$) with fine-mesh $GCI_{\text{fine}} < 1\text{–}2\%$.
   - **Experimental Validation:** ORNL PTSE-1/2 or NESC-1 thermal-shock cleavage/tearing timing, plus Bouchard (2007) / NeT TG1 & TG4 measured weld residual profiles.

### Wave C — Locking-Free Auto Limit-Load, Annex 9G.4 $J$-Inferred $\sigma_{\text{ref}}$, and 1D COA (Annex 9E / LBB)
**Target crates:** `crates/engine/src/ffs.rs`, `crates/engine/src/cmd/ffs.rs`.

1. **Dual-Mode Automated $L_r$ Engine (Replaces Annex 9C):**
   - **Mode 1 (EPP Global Collapse):** Clone the cracked model, strip all thermal, residual, and displacement-controlled secondary loads, enforce locking-free elements (`Hex20R` / $\bar{B}$ / hybrid) with `Plastic::Bilinear { hardening_modulus: 0.0 }` and small-strain kinematics, and solve to a verified collapse plateau ($dP/du \to 0$) via `arc_length()` (`crates/solver/src/nonlinear.rs:2782`).
   - **Mode 2 (Annex 9G.4 / API TR 579-A $J$-Inferred $\sigma_{\text{ref}}$):** For shallow part-through surface cracks in thick shells and nozzles, infer $\sigma_{\text{ref}}$ by intersecting the elastic-plastic $J$-integral locus with the material-specific $J_{\text{ref}}$ threshold derived from the 0.2% offset yield strain.
2. **1D Line-Integral COA Extraction (Annex 9E / LBB):**
   - Integrate $\text{COA} = \int_0^{2c} \max(u_n^+(s) - u_n^-(s), 0)\,ds$ ($\text{m}^2$) along ID, mid-wall, and OD crack-mouth chains of `crack_face` (applying $2\times$ symmetry only for half-crack models).
   - Output $\text{COA}_{\text{ID}}$, $\text{COA}_{\text{mid}}$, $\text{COA}_{\text{OD}}$, choking area $\min(\text{COA}_{\text{ID}}, \text{COA}_{\text{OD}})$, maximum opening $\delta_{\max}$, diagnostic $\text{COV}$, and an explicit closure warning whenever $\min u_n < 0$ (since `Hex20` mortar contact is currently unsupported).
3. **Wave C V&V 10 Gate (Same PR):**
   - **Code Verification:** Locking-free arc-length von Mises $P_L$ on SENT plate and axially cracked cylinder within $\le 3\%$ of **von Mises-matched** Miller (1988) / Lei (2008) solutions (explicitly confirming the $2/\sqrt{3}$ factor against Tresca); Annex 9G.4 $J$-inferred $\sigma_{\text{ref}}$ within $\le 3\%$ of ASME PVP2021-61075 thick-wall cylinders; 1D FEA COA on an $R/t = 10$ circumferential through-wall pipe within $\le 5\%$ of Paris & Tada (NUREG/CR-3464) and Annex 9E.2 / GE-EPRI.
   - **Calculation Verification:** 3-mesh $GCI_{\text{fine}} < 2\%$.
   - **Experimental Validation:** Battelle Degraded Piping and IPIRG-1 combined-load pipe tests (NUREG/CR-6765).

### Wave D (Completeness Horizon) — Sections 9.3.6 & 9.5.1
- **Sec. 9.3.6:** ASME Section XI-aligned multi-flaw proximity, interaction, and recategorization pre-processor.
- **Sec. 9.5.1:** Subcritical fatigue and SCC crack-growth remaining-life integration using Annex 9F Table 9F.5 / ASME VIII-3 Paris laws over cyclic $\Delta K$.

## 4. Master Research & ASME V&V 10-2019 Benchmark Matrix

| Wave | Feature / Annex | Verified Primary References | V&V 10-2019 Tier & Quantitative Pass Gate |
| :--- | :--- | :--- | :--- |
| **A** | **9F** Toughness, **9I** Front Avg & **9J** MAT/MPT | **API 579-2 / ASME PTB-14 (2023)** Part 9; **ASTM E1921**; **Heerens & Hellmann (2002)**, *Eng. Fract. Mech.* 69(4):421–449 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2FS0013-7944%2801%2900067-4)); **Wallin (2002)**, *Eng. Fract. Mech.* 69(4):451–481 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2FS0013-7944%2801%2900071-6)) | **Code:** PTB-14 Part 9 Level 2/3, Eq. 9F.46, US caps, 9I, 9J MAT/MPT within $< 0.5\%$. **Exp. Validation:** Euro Dataset 5%/50%/95% scatter & 12.5–100 mm size scaling. |
| **A** | **9H** Constraint ($T$-stress) | **WRC Bulletins 577 & 590**; **Wallin, K. (2001)**, *Eng. Fract. Mech.* 68(3):303–328 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2FS0013-7944%2800%2900067-9)); **Blanks, D. (2025)**, ASME PVP2025-151832; **Ainsworth & O'Dowd (1995)**, *J. Press. Vessel Technol.* 117(3):260–267 ([DOI](https://doi.org/10.1115/1.2842121)) | **Code:** Annex 9H $\Delta T_0 = T/10$ ($T < 0$), $T_{\min}$ cap, and Blanks PVP2025 ($-10.5\text{ MPa} \to -1.1\text{ }^\circ\text{C}$) within $< 0.5\%$. |
| **A & B** | $\Phi$ **Factor** & Non-Proportional Residual $J$ | **Lei, Y. (2005)**, *Eng. Fract. Mech.* 72(4):577–596 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.engfracmech.2004.04.003)); **Ainsworth, R. A. (2012)**, *Eng. Fract. Mech.* 96:558–569 ([DOI](https://dx.doi.org/10.1016/j.engfracmech.2012.09.009)) | **Code:** $\Phi$ vs. API 579-1 Sec. 9.4.3 / PTB-14 within $< 0.5\%$ (incl. $L_r \to 0$); dual-RHS $K_{\text{total}} = K_P + K_{SR}$; combined EPFM $J$ ring spread $< 2\%$. |
| **B** | **Heat BCs**, Transient Shock & Thermal $K_I$ | **Shih, Moran & Nakamura (1986)**, *Int. J. Fract.* 30(2):79–102 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1007%2FBF00034019)); **Walters, Paulino & Dodds (2004)**, *Int. J. Solids Struct.* 41:1081–1118 & **(2006)** *J. Eng. Mech.* 132(1):1–15; **ORNL PTSE-1/2** (NUREG/CR-4106, NUREG/CR-4888); **Rintamaa et al. (2001)** NESC-1, *IJPVP* 78:125–135 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2FS0308-0161%2801%2900027-8)) | **Code:** Steady + transient thermoelastic plate/cylinder ($r_{\text{tube}} < R_{\text{front}}$): $J$ vs. $J(K) < 2\%$, ring spread $< 1\%$. **Calc. Verif.:** 3-mesh $GCI_{\text{fine}} < 1\text{–}2\%$. **Exp. Validation:** PTSE-1/2 or NESC-1 cleavage/tearing timing. |
| **B** | **9D** Weld Residual Stress | **Bouchard, P. J. (2007)**, *IJPVP* 84(4):195–222 ([DOI](https://doi.org/10.1016/j.ijpvp.2006.10.006)); **Smith et al. (2014)** NeT TG1 & **Smith et al.** NeT TG4, *IJPVP* ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.ijpvp.2017.09.003)) | **Code + GCI:** Step-0 equilibrium residual $< 10^{-8}$, self-equilibrium on axial profiles only, $J_7/J_8$ ring spread $< 2\%$. **Exp. Validation:** Bouchard (2007) / NeT TG1 & TG4 measured profiles. |
| **C** | **Auto Limit-Load** & **9G.4** $J$-Inferred $\sigma_{\text{ref}}$ | **Miller, A. G. (1988)**, *IJPVP* 32:197–327 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2F0308-0161%2888%2990073-7)); **Lei, Y. (2008)**, *IJPVP* 85(12):825–850 ([DOI](https://www.google.com/search?q=https%3A%2F%2Fdoi.org%2F10.1016%2Fj.ijpvp.2008.09.001)); **ASME PVP2021-61075**; **API TR 579-A** | **Code + GCI:** Locking-free arc-length von Mises $P_L$ within $\le 3\%$ of **von Mises-matched** Miller/Lei; Annex 9G.4 $J$-inferred $\sigma_{\text{ref}}$ within $\le 3\%$ of PVP2021-61075; 3-mesh $GCI_{\text{fine}} < 2\%$. |
| **C** | **9E** Crack Opening Area & LBB | **Paris & Tada (1983)**, *NUREG/CR-3464*; **Scott, Olson & Wilkowski (2002)**, *NUREG/CR-6765* ([PDF](https://www.nrc.gov/docs/ML0217/ML021720594.pdf)); **ASME V&V 10-2019** & **Roache GCI** | **Code + GCI:** 1D ID/mid/OD COA on $R/t = 10$ circumferential through-wall pipe within $\le 5\%$ of Paris-Tada / Annex 9E.2; $GCI_{\text{fine}} < 2\%$. **Exp. Validation:** Battelle/IPIRG-1 combined-load pipe tests. |
