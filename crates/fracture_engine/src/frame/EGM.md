# frame

## Overview
Crack-front topology, orthonormal local triad construction, front curvature fitting, displaced front-stretch (`e33`), and front virtual-advance area (`A_q`) integration for `crates/fracture_engine`.

## Interface
- `pub mod curvature`, `pub mod front`, `pub mod front_area`, `pub mod triad` (`src/frame/mod.rs`)
- `front.rs`: `DEFAULT_BOX_TOL_RELAT` (`3.0e-4`), `FrontOrder` (`Linear`, `Quadratic`), `SymmetryPlane` (`None`, `CrackPlaneX2`, `FrontNormalX3`, `QuarterX2X3`), `CrackFront` (`build`, `segment_count`, `segment_node_indices`, `corner_indices`, `is_collinear`)
- `triad.rs`: `AdvanceHint` (`Direction`, `AwayFromPoint`, `PerStation`, `resolve_for_station`), `LocalTriad` (`origin`, `axes`, `from_normal_and_tangent`, `point_to_local`, `vector_to_local`, `mat3_to_local`, `voigt_stress_to_local_mat3`, `voigt_stress_to_local`, `voigt_strain_to_local`), `compute_station_tangent`
- `curvature.rs`: `CurvatureMode` (`Auto`, `Circular`), `CurvatureFit` (`Straight`, `Circle`, `QuadraticPoly`, `QuarticPoly`, `kappa`, `project_local`), `rotate_mat3_to_moving_triad`, `fit_station_curvature`, `compute_e33`
- `front_area.rs`: `compute_front_q_area`

## Invariants
- **Deterministic iteration**: Uses `BTreeSet<u32>` for `CrackFront::all_front_nodes`, sorted/deduped `Vec<u32>` for `CrackFront::coincident_nodes`, and `BTreeMap<usize, [f64; 3]>` for `tangent_override` in `compute_station_tangent` (zero `HashMap`/`HashSet`).
- **Deterministic `f64` accumulation**: `compute_arc_lengths` (`front.rs`), `average_unit_tangents` (`triad.rs`), `compute_e33` (`curvature.rs`), and `compute_front_q_area` (`front_area.rs`) accumulate sequentially in fixed segment and Gauss-Legendre quadrature order.
- **Front topology**: `CrackFront::build` forbids `FrontNormalX3`/`QuarterX2X3` with `closed_loop`, enforces minimum node counts (`Linear`: `>= 2` open / `>= 3` closed; `Quadratic`: odd `>= 3` open / even `>= 4` closed), and requires `dist3 > 1e-12` between consecutive nodes.
- **Orthonormal triad**: `LocalTriad::from_normal_and_tangent` enforces right-handed `(X_1, X_2, X_3)` with `dot(x1, hint_vec) >= 0.0` (flipping `x1` and `x3` together if negative).
- **Curvature & `A_q` guards**: `fit_station_curvature` returns `CurvatureFit::Straight` when `local_xz.len() < 3`, `seg_len <= 0.0`, or `(fit.kappa() * seg_len).abs() <= 1.0e-6`; `compute_front_q_area` requires `front_q_values.len() == front.front_nodes.len()` and `a_q.is_finite() && a_q > 0.0`.
- **Centered relative tangents & rationalized `compute_e33`**: Quadratic crack-front tangents in `front.rs` (`compute_arc_lengths`), `triad.rs` (`quad_segment_tangent`), `front_area.rs` (`compute_front_q_area`), and `curvature.rs` (`compute_e33`) evaluate derivatives from centered relative coordinates `(p1 - p0)`, `(p2 - p0)` (and relative displacements `(u1 - u0)`, `(u2 - u0)` in `compute_e33`) to prevent large-offset cancellation; `compute_e33` computes segment stretch via the rationalized identity `(2 * dot(dp, du) + dot(du, du)) / (||dp + du|| + ||dp||)` and rejects non-finite lengths (`FractureError::DegenerateFront`).

## Side Effects
- None

## Verification
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
