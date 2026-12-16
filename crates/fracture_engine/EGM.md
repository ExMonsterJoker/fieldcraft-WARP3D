# fracture_engine Blueprint

## System Overview
`crates/fracture_engine` is the Layer 1B stateless 3D fracture-mechanics post-processor in `Fracture-Mechanics-in-Rust`. It consumes converged finite-element fields from Layer 1A (`fieldcraft-WARP3D` via `fem::snapshot::GaussPointSnapshot`) and produces deterministic, versioned `FractureStepResult` (`schema_version = 1`) outputs for Layer 2 (`crates/ffs_part9`).

## Subdirectories & System Boundaries
- [src](./src/EGM.md) — Core stateless post-processor library (`snapshot`, `frame`, `domain`, `interaction`, `result`, `driver`, internal `assemble`).
- [examples](./examples/EGM.md) — Standalone CLI binaries for deterministic `.json.gz` fixture generation, WARP3D `.inp` deck emission, and V&V provenance reporting (`vv_report`).
- `tests/` — Integration and benchmark verification gates (`stage0_scaffolding`, `bm01`..`bm06`); excluded from package contracts.

## Global Invariants
- **Deterministic iteration**: Zero `HashMap` or `HashSet` in `crates/fracture_engine/src`; ordered `BTreeMap`, `BTreeSet`, and sorted `Vec` collections throughout.
- **`f64` bit-identity**: Deterministic sequential `f64` accumulation order across elements, Gauss points, stations, and rings, producing 0-ULP bit-identical outputs (`f64::to_bits`), with `#![forbid(unsafe_code)]` and `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]` in `src/lib.rs`.
- **`KinematicsMode::FiniteStrain` & mechanical-only guards**: Static and runtime exclusions surface `FractureError::UnsupportedFiniteStrainCombination(FiniteStrainConflict::*)` for `EigenstrainGradient`, `InitialStateJ7J8`, `ActiveThermalStrain`, `ActiveInitialEigenstrain`, and `InteractionIntegral` (while `CrackFaceLoad` is supported under `FiniteStrain` via `ReferenceDead` or scalar-pressure `DeformedFollower`). `evaluate_all` degrades `FiniteStrain` or elastic-plastic/baseline-present interaction integrals to `InteractionOutcome::Inapplicable`, while permitting small-strain linear-elastic Step-0 `InitialFields::stress` under `ResidualFormulation::InitialStateJ7J8 { baseline: None, .. }`.
- **`FractureStepResult` (`schema_version = 1`) boundary**: `PreparedDomain::evaluate_j`, `evaluate_interaction`, and `evaluate_all` emit versioned `serde` DTOs (`RESULT_SCHEMA_VERSION = 1`) as the stable Layer 1B -> Layer 2 (`crates/ffs_part9`) contract.
- **Layer 1A read-only boundary**: Post-processing consumes `fem::snapshot::GaussPointSnapshot` read-only without modifying solver state.

## Global Side Effects
- Library (`src/`): None (pure in-memory post-processing; `snapshot::fieldcraft::apply_consistent_face_tractions` mutates caller-supplied `Model`/`Step` only when explicitly called).
- CLI binaries (`examples/`): Write deterministic `.json.gz` fixtures + `manifest.json` under `test/fixtures/meshes/`, optional WARP3D `.inp` decks under `--emit-warp3d-deck(s) <dir>`, and `artifacts/vv_report.{json,md}` (spawning `git rev-parse HEAD` in `vv_report`).

## System Verification
- Run: `cargo clippy --workspace --all-targets --locked -- -D warnings`
- Run: `cargo test -p fracture_engine --lib --locked --message-format=short`
- Run: `cargo test -p fracture_engine --test stage0_scaffolding --test bm01a_code_verif --test bm01c_q_symmetry --release --locked --message-format=short`
