# interaction

## Overview
Mechanical two-state interaction integrals for linear-elastic stress intensity factors (`K_I`, `K_II`, `K_III`) and `T`-stresses (`T_11`, `T_33`), including Williams auxiliary fields, curvilinear polar projection, and crack-face `I_face` integration.

## Interface
- `pub mod aux_fields`, `pub mod face_i`, `pub mod m_integral`, `pub mod polar` (`src/interaction/mod.rs`)
- `polar.rs`: `PolarPoint`, `polar_coords`
- `aux_fields.rs`: `AuxMode`, `ALL_AUX_MODES`, `AuxFieldPoint`, `eval_aux_field`
- `m_integral.rs`: `evaluate_interaction_bar`
- `face_i.rs`: `reorder_face_nodes_l603`, `evaluate_interaction_face_bar`

## Invariants
- **Deterministic iteration & `f64` accumulation**: `evaluate_interaction_bar` (`m_integral.rs`) and `evaluate_interaction_face_bar` (`face_i.rs`) use `BTreeSet<u32>`/`BTreeMap<u32, Vec<usize>>` (zero `HashMap`/`HashSet`) and accumulate in sorted `elem_label`, face-index, and quadrature-point order.
- **Polar singularity guard**: `polar_coords` (`polar.rs`) requires `r.is_finite() && r > 1.0e-15`, returning `FractureError::DegenerateFront` otherwise.
- **Element, Jacobian & metric guards**: `evaluate_interaction_bar` (`m_integral.rs`) supports only `ElementKind::Hex8` and `ElementKind::Hex20`, requires `det_j.is_finite() && det_j > 0.0` (and finite `jac_inv`; `FractureError::SnapshotError(fem::Error::Degenerate(..))`), and requires `h3 = 1.0 + polar.kappa_local * polar.x_signed` to be finite and `> 1.0e-12` when `kappa_local != 0.0` (`FractureError::DegenerateFront`).
- **Face `I_face` & `T_11` traction guards**: `reorder_face_nodes_l603` (`face_i.rs`) requires `local_face.len()` to be `4` or `8`; `evaluate_interaction_face_bar` requires `area_jac.is_finite() && area_jac > 0.0`, finite runtime `FaceTractionField` outputs in both `front_face_traction_and_polar` and `traction_tilde`, `n_hat_l[1].abs() >= 1.0e-6`, `!(ave_x2.abs() > 1.0e-12 && ave_x2 * n_hat_l[1] >= 0.0)`, evaluates face tangents from centered differences `(pg - p0)`, and rejects nonzero tangential traction `t_tilde[0].abs() > 1.0e-12 * t_norm.max(1.0)` when `gp_q.abs() > 1e-15` (`FractureError::UnsupportedTangentialTractionInTStress`).

## Side Effects
- None

## Verification
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
