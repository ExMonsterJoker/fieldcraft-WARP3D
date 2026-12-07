# domain

## Overview
Topological ring expansion, virtual crack-extension `q`-fields, halo Gauss-point extrapolation, and domain/crack-face `J`-integral evaluation (small-strain `J1+J2`, `J6`, `J7+J8`, `J_face`, and finite-strain `J_mech`) for `crates/fracture_engine`.

## Interface
- `pub mod extrap`, `pub mod face_j`, `pub mod j_integral`, `pub mod q_field`, `pub mod rings` (`src/domain/mod.rs`)
- `rings.rs`: `StationKind`, `RingPlan`, `expand_uniform_rings`, `expand_pointwise_rings`
- `q_field.rs`: `FrontQOrder`, `PointwiseStyle`, `QProfile`, `element_q_values`, `front_nodal_q_values`
- `extrap.rs`: `hex8_extrap_matrix`, `hex20_ls_extrap_matrix`, `extrapolate_scalar_halo`, `extrapolate_voigt6_halo`, `eval_element_scalar_dx1`, `eval_element_voigt6_dx1`, `extrapolate_small_strain_halo`
- `j_integral.rs`: `J7J8Inputs`, `SmallStrainVolumeJBar`, `evaluate_small_strain_j_mech_bar`, `evaluate_finite_strain_j_mech_bar`, `evaluate_small_strain_j_volume_bar`
- `face_j.rs`: `face_to_hex_xi`, `evaluate_small_strain_j_face_bar`

## Invariants
- **Deterministic iteration**: Uses `BTreeMap` and `BTreeSet` exclusively (zero `HashMap`/`HashSet`) in `rings.rs`, `extrap.rs`, `j_integral.rs`, and `face_j.rs`. `RingPlan.elements` is ordered via `BTreeSet` iteration.
- **Deterministic `f64` accumulation**: `evaluate_j_volume_bar_inner` (`j_integral.rs`), `evaluate_small_strain_j_face_bar` (`face_j.rs`), and halo extrapolations (`extrap.rs`) iterate elements in sorted `elem_label` order and Gauss points in fixed rule/tensor-product order.
- **`KinematicsMode::FiniteStrain` path**: `evaluate_finite_strain_j_mech_bar` (`j_integral.rs`) checks `det(F).is_finite() && det_f > 0.0` on the constant-`q` straight-front early-continue path and computes PK1 stress via `fem::snapshot::pk1_stress(&gp.f, &gp.sigma)` on the full quadrature path.
- **Element & Jacobian guards**: Volume and face integrators support only `ElementKind::Hex8` and `ElementKind::Hex20`, reject `det_j <= 0.0`, reject degenerate curvilinear metric `!h3.is_finite() || h3 <= 1.0e-12`, and require baseline GP-count parity (`FractureError::BaselineMismatch`).
- **Face `J` guards**: `evaluate_small_strain_j_face_bar` (`face_j.rs`) rejects `!area_jac.is_finite() || area_jac <= 0.0` and inverted/non-crack-plane outward normals (`n_hat_l[1].abs() < 1.0e-6` or `ave_x2 * n_hat_l[1] >= 0.0`).

## Side Effects
- Lazy one-time `OnceLock` initialization of static extrapolation matrices `HEX8_EXTRAP` and `HEX20_LS_EXTRAP` (`src/domain/extrap.rs:hex8_extrap_matrix`, `hex20_ls_extrap_matrix`).

## Verification
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
