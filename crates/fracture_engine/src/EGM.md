# src

## Overview
Stateless 3D fracture mechanics post-processor library (`crates/fracture_engine/src`). `ExMonsterJoker/fieldcraft-WARP3D` (`warp3d/develop`) is the single canonical source of truth for `crates/fracture_engine`, superseding the standalone `WARP3D-RUST` repository (`ExMonsterJoker/Fracture-Mechanics-in-Rust`) frozen at tag `fracture-engine-oracle-v1`. Consumes converged finite-element fields from Layer 1A (`fieldcraft-WARP3D`) exclusively through `fem::snapshot::GaussPointSnapshot` and produces deterministic, versioned `FractureStepResult` (`schema_version = 1`) outputs for Layer 2 (`crates/ffs_part9`).

## Interface
- **Submodules**:
  - `./snapshot/EGM.md` — Read-only `GaussPointSnapshot` boundary, `FractureContext`, `DomainSubsetCache`, `InitialStateBaseline`, `FieldCraftContext`, `AnalyticalSnapshot`
  - `./frame/EGM.md` — Crack-front topology (`CrackFront`), `LocalTriad`, `CurvatureFit`, `compute_e33`, `compute_front_q_area`
  - `./domain/EGM.md` — Ring expansion, `q`-fields, halo extrapolation, and volume/face `J`-integrals
  - `./interaction/EGM.md` — Two-state interaction integrals for `K_I`, `K_II`, `K_III`, `T_11`, `T_33`
- **Crate-root re-exports (`src/lib.rs`)**:
  - Driver & config: `DomainConfig`, `PreparedDomain`, `ResidualFormulation`
  - Frame: `AdvanceHint`, `CrackFront`, `CurvatureFit`, `CurvatureMode`, `DEFAULT_BOX_TOL_RELAT`, `FrontOrder`, `LocalTriad`, `SymmetryPlane`
  - Domain: `FrontQOrder`, `PointwiseStyle`, `QProfile`
  - Result DTOs: `RESULT_SCHEMA_VERSION` (`1`), `FractureStepResult`, `StationResult`, `RingJTerms`, `InteractionOutcome`, `InteractionStationResult`, `InteractionRingTerms` (with optional `i_mech`, `i_therm`, `i_init`, `i_face`), `KinematicsMode`, `PlaneConstraint`, `StepMetadata`
  - Snapshot: `AnalyticalSnapshot`, `CrackFaceLoad`, `CrackFaceTractionSet`, `DomainSubsetCache`, `ElementEntry`, `FaceLoadKinematics`, `FaceTractionField`, `FieldCraftContext`, `FractureContext`, `InitialStateBaseline`, `LoadSchedule`, `TractionSpec`, `apply_consistent_face_tractions`
  - Errors & diagnostics: `FractureError`, `FiniteStrainConflict`, `MechanicalOnlyDiagnostic`, `MechanicalOnlyReason`, `Result<T>`
- **`driver.rs`**: `ResidualFormulation` (`None`, `EigenstrainGradient`, `InitialStateJ7J8`), `DomainConfig`, `PreparedDomain` (`new`, `evaluate_j`, `evaluate_interaction`, `evaluate_all`, `capture_baseline`, `with_residual`, `halo_elements`, `young`, `poisson`, `station_count`, `front`, `summary_ring_range`)
- **`result.rs`**: `FractureStepResult` (`schema_version`, `step_index`, `increment`, `load_factor`, `kinematics_mode`, `plane_constraint`, `summary_ring_range`, `stations`), `StationResult`, `RingJTerms`, `InteractionOutcome` (`NotRequested`, `Computed`, `Inapplicable`), `InteractionStationResult`, `InteractionRingTerms`, `KinematicsMode` (`SmallStrain`, `FiniteStrain`), `PlaneConstraint` (`PlaneStrain`, `PlaneStress`), `StepMetadata`
- **`assemble.rs` (`mod assemble`, crate-internal)**: `symmetry_factor`, `effective_modulus`, `assemble_station_j`, `assemble_station_interaction`

## Invariants
- **Safety & panic-freedom**: `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]` (`src/lib.rs`).
- **Deterministic iteration**: Zero `HashMap` or `HashSet` anywhere in `crates/fracture_engine/src`; uses ordered `BTreeMap`, `BTreeSet`, and sorted `Vec` slices (`crack_faces_by_elem` sorted by `(face_idx, idx)` in `driver.rs`).
- **`f64` bit-identity**: Deterministic sequential `f64` summation and reduction order across elements, Gauss points, and ring numbers (`assemble_station_j`, `assemble_station_interaction`, and domain/interaction integrators) for 0-ULP bit-identical outputs (`f64::to_bits`).
- **`KinematicsMode::FiniteStrain` guards**:
  - Static exclusions in `PreparedDomain::new` and `PreparedDomain::with_residual`: rejects `EigenstrainGradient` and `InitialStateJ7J8` with `FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::*)` (crack-face loads are supported under `FiniteStrain`).
  - Method exclusions in `evaluate_interaction`: rejects `FiniteStrainConflict::InteractionIntegral`; `evaluate_all` degrades gracefully to `InteractionOutcome::Inapplicable` with `finite_strain_active: true`.
  - Runtime exclusions in `evaluate_j_with_cache`: rejects active thermal strain (`max_norm_inf(&gp.eps_thermal) > 1.0e-12` -> `FiniteStrainConflict::ActiveThermalStrain`) and active initial eigenstrain (`max_norm_inf(&gp.eps_initial) > 1.0e-12` -> `FiniteStrainConflict::ActiveInitialEigenstrain`).
- **Domain & mechanical-only guards**: `verify_homogeneous_domain` enforces relative `E` and `nu` differences `<= 1.0e-12`; `check_mechanical_only` enforces `max_plastic_strain <= 1e-12`, `max_w_plastic_0 <= 1e-12 * max_domain_w_elastic.max(f64::EPSILON)`, `!baseline_present`, and `!finite_strain_active` (permitting linear-elastic Step-0 `InitialFields::stress` under `SmallStrain` with `ResidualFormulation::InitialStateJ7J8 { baseline: None, .. }` via recovered `eps^{init,eff} = eps^{tot} - eps^{th} - C^{-1} sigma`, as well as active thermal/eigenstrain when inclusion toggles match).
- **Output & reduction finiteness**: `driver.rs` uses `nan_propagating_max` in `max_norm_inf`, `prepare_halo_eigenstrains`, and `check_mechanical_only` (preventing IEEE `f64::max` from masking `NaN`), and enforces `verify_step_result_finite` before returning from `evaluate_j`, `evaluate_interaction`, and `evaluate_all`.
- **Front eigenstrain strictness & centered tangents**: `assemble.rs::compute_front_eigenstrain` requires every active front node to exist in `Some(map)` (`FractureError::InvalidInput`), rejects non-finite `total_len`, and evaluates quadratic front tangents from centered differences `(p1 - p0)`, `(p2 - p0)` to avoid large-offset cancellation.
- **`FractureStepResult` (`schema_version = 1`) boundary**: `evaluate_j`, `evaluate_interaction`, and `evaluate_all` always emit `FractureStepResult` with `schema_version = RESULT_SCHEMA_VERSION` (`1`) and ordered `stations: Vec<StationResult>` for downstream `crates/ffs_part9` consumption.

## Side Effects
- None (pure stateless, read-only post-processor over `GaussPointSnapshot`; `domain::extrap` performs lazy one-time `OnceLock` initialization of static extrapolation matrices, and `snapshot::fieldcraft::apply_consistent_face_tractions` mutates caller-supplied `Model`/`Step` only when explicitly invoked).

## Verification
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
