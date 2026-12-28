# Fork-Only FEA Verification Invariants (`fieldcraft-WARP3D`)

Complements upstream `docs/verification.md` without modifying upstream docs.

## 1. Domain `J`-Integral & Sign Conventions
- Outward normal `m_j` points **from the solid into the crack cavity** (on upper face `Gamma_c+`,
  `m = (0, -1, 0)`).
- Applied internal opening pressure `p > 0` yields traction `t_i = -p m_i`, so the leading minus
  sign in `-int_{Gamma_c} (t_i u_{i,k} - W m_k) q_k dGamma` contributes positively to `J`.
- Non-planar / kinked crack faces retain `+W m_k q_k` (it vanishes only when `q` is tangent to a
  flat crack).
- Homogeneity invariant: `crates/fracture_engine/src/driver.rs:verify_homogeneous_domain` rejects
  inhomogeneous elastic halos (`InhomogeneousElasticDomain`), so `C_{ijpq,k}` is intentionally not
  assembled unless homogeneity enforcement is lifted.
- Metric naming: `fork/fea_ratchets.json` standardizes on `ring_spread_pct`
  (`100 * (max - min) / |mean|`, matching `crates/fracture_engine/src/assemble.rs:74`), distinct
  from dimensionless `ring_spread` in `crates/fracture_engine/src/contract.rs:118`.
- Absolute floor watchlist exercised by `inv::unit_scaling_m_pa_vs_mm_mpa`:
  - `crates/fracture_engine/src/domain/face_j.rs:213` (`ave_x2.abs() > 1.0e-12`, length-dependent)
  - `crates/fracture_engine/src/driver.rs:913-914` (`e0.abs().max(1.0)`, safe for Pa/MPa, note for
    normalized `E < 1.0` tests)
  - `crates/fracture_engine/src/domain/extrap.rs:53` (`diag.abs() > 1e-20`, dimensionless in
    natural coords)

## 2. `Hex20R` Patch Rank Gate (F-03)
- Require at least a `2x2x2` patch (`2x1x1` retains 3 hourglass modes when regular and a soft
  `1.44e-07` mode when distorted).
- Pin fixture to `AR = 1`, `nu = 0.3` (or calibrate the `lambda7` floor to `AR` and `nu`).
- Always enforce `lmax > 0`, `lambda1_ratio > -1e-12`, and `abs(lambda6_ratio) < 1e-12` so
  indefinite modes cannot slip past sign-blind checks.

## 3. Collapsed Quarter-Point `Hex20` Wedge (F-04)
- Sample `det(J)` at **`3x3x3` Gauss points** (not `2x2x2`) and emit dimensionless
  `min_det_j / max_det_j > 0.0`.
- Sample the LEFM `1/sqrt(r)` slope along the **straight radial edges (`eta = +/-1`)**, never the
  interior ray (`eta = 0`), because serendipity `Hex20` has no mid-face node.
- For EPFM untied crack-tip blunting, test `(1/r) du/dtheta` or CTOD rather than `eta = -1` `du/dr`.

## 4. `M`-Integral Curved-Front Terms
- `crates/fracture_engine/src/interaction/m_integral.rs` (`accumulate_mode_contributions`, lines
  420–451 at `0dafc401`) already includes `term_extra` (`compat + l33_rem + div_sig_aux` scaled by
  `kappa_over_h3 * q_gp`) plus auxiliary eigenstrain integrals `i_therm_bar` and `i_init_bar`.
