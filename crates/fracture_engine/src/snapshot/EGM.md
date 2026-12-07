# snapshot

## Overview
Read-only finite-element snapshot boundary, mesh/load context (`FractureContext`), lazy domain-subset cache (`DomainSubsetCache`), initial-state baseline (`InitialStateBaseline`), `fieldcraft-model` adapter (`FieldCraftContext`), and analytical snapshot provider (`AnalyticalSnapshot`) for `crates/fracture_engine`.

## Interface
- `pub mod analytical`, `pub mod baseline`, `pub mod context`, `pub mod fieldcraft` (`src/snapshot/mod.rs`)
- `pub(crate) use fieldcraft::quad_face_shape` (`src/snapshot/mod.rs`; crate-internal only)
- `context.rs`: `ElementEntry` (`expected_gp_count`), `FaceTractionField` (`Pressure`, `Traction`, `pressure`, `traction`, `evaluate_traction`), `TractionSpec` (`UniformPressure`, `UniformTraction`, `Field`, `evaluate_traction`), `LoadSchedule` (`GlobalLoadFactor`, `PiecewiseLinear`, `evaluate`), `CrackFaceLoad`, `FractureContext` (`validate`, `node_coords`, `element_face_nodes`, `node_to_elements`), `DomainSubsetCache` (`populate`, `load_factor`, `increment`, `gauss_points`, `displacement`, `element_labels`, `element_count`, `node_count`)
- `baseline.rs`: `InitialStateBaseline` (`capture`, `capture_from_cache`, `validate_against_cache`, `captured_increment`, `captured_load_factor`, `element_gp_counts`, `w_plastic_0`)
- `fieldcraft.rs`: `CrackFaceTractionSet` (`faces`, `registered_load_names`), `FieldCraftContext` (`from_model`, `from_model_with_tractions`), `apply_consistent_face_tractions`
- `analytical.rs`: `AnalyticalSnapshot` (`new`, `insert_element`, `insert_node_displacement`, `from_fields`, `impl fem::snapshot::GaussPointSnapshot`)

## Invariants
- **Deterministic iteration**: Uses `BTreeMap` and `BTreeSet` exclusively (zero `HashMap`/`HashSet`) across `FractureContext`, `DomainSubsetCache`, `InitialStateBaseline`, `FieldCraftContext`, and `AnalyticalSnapshot` (`src/snapshot/context.rs`, `baseline.rs`, `fieldcraft.rs`, `analytical.rs`).
- **DomainSubsetCache deduplication**: `DomainSubsetCache::populate` deduplicates `halo_elements` into `BTreeSet<u32>` and queries each unique element and node from `GaussPointSnapshot` at most once in sorted order, enforcing `pts.len() == expected_gp_count()` (`FractureError::RulePointCountMismatch`).
- **Supported elements & quadrature**: `ElementEntry::expected_gp_count` supports only `(Hex8, Rule::Hex(2))` -> 8, `(Hex20, Rule::Hex(2))` -> 8, and `(Hex20, Rule::Hex(3))` -> 27 (`src/snapshot/context.rs:ElementEntry::expected_gp_count`).
- **Context validation**: `FractureContext::validate` enforces finite coordinates, `Hex8`/`Hex20` kinds, exact node counts, `young > 0.0` (finite), `-1.0 < poisson < 0.5` (finite), and valid `crack_faces` references.
- **Baseline ordering**: `InitialStateBaseline::validate_against_cache` requires `cache.increment() > self.captured_increment` (`FractureError::InvalidBaselineIncrement`) and exact element/GP-count parity (`FractureError::BaselineMismatch`).
- **Consistent face tractions**: `apply_consistent_face_tractions` requires non-empty `Hex8`/`Hex20` faces, 1-based face indices, positive finite face Jacobian, finite traction, and `step.loads.len() + nonzero_forces.len() <= MAX_STEP_ITEMS` (`FractureError::StepLoadLimitExceeded`); accumulates nodal forces deterministically in `BTreeMap<u32, [f64; 3]>` over 4x4 `gauss_legendre(4)` quadrature.

## Side Effects
- `apply_consistent_face_tractions` (`src/snapshot/fieldcraft.rs`) mutates `Model` and `Step` via `model.add_set`, `model.add_load` (`Load::Force`, `Distribution::PerNode`), and `step.loads.insert`.
- All other types and functions in `src/snapshot` are read-only and side-effect-free.

## Verification
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
