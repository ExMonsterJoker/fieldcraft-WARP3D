# examples

## Overview
Standalone CLI binaries for deterministic `.json.gz` Hex20 crack-mesh fixture generation (`generate_stage1b_fixtures`, `generate_stage2b_fixtures`, `generate_stage3a_fixtures`, `generate_stage3b1_fixtures`, `generate_stage3b2_fixtures`), optional WARP3D `.inp` deck emission, and Verification & Validation provenance reporting (`vv_report`).

## Interface
- `vv_report.rs`: `main() -> Result<(), Box<dyn Error>>` (no CLI flags), `PINNED_FIELDCRAFT_REV` (`"326ec9a6"`), `VvReport`, `Provenance`, `FixtureInventory`, `BenchmarkEntry`
- `generate_stage1b_fixtures.rs`: `main() -> Result<(), String>`, optional `--emit-warp3d-deck <dir>`
- `generate_stage2b_fixtures.rs`: `main() -> Result<(), String>`, optional `--emit-warp3d-decks <dir>`
- `generate_stage3a_fixtures.rs`: `main() -> Result<(), String>`, optional `--emit-warp3d-decks <dir>`
- `generate_stage3b1_fixtures.rs`: `main() -> Result<(), String>`, optional `--emit-warp3d-decks <dir>`
- `generate_stage3b2_fixtures.rs`: `main() -> Result<(), String>`, optional `--emit-warp3d-decks <dir>`

## Invariants
- **Deterministic collections & manifest ordering**: All fixture generators use `BTreeMap`/`BTreeSet` (zero `HashMap`/`HashSet`) and sort `manifest.entries` by `name`; `vv_report.rs` uses `BTreeSet` and sorts `verified_entries` by `name`.
- **Jacobian & size gates**: Fixture generators validate `CrackMeshFixture` (`schema_version: 1`) and/or `verify_positive_jacobians` (`det(J) > 0.0` at `Rule::Hex(3)` Gauss points) before gzipping, and enforce `total_bytes <= 26_214_400` (25 MiB).
- **Provenance & SHA-256 verification**: `vv_report.rs` fails if `Cargo.lock` does not pin `fieldcraft-WARP3D.git?rev=326ec9a6#<sha>`, if any manifest entry fails SHA-256/byte-size checks, or if any unmanifested file exists in `test/fixtures/meshes/` or `test/fixtures/warp3d_golden/`.

## Side Effects
- `vv_report`: Spawns `git rev-parse HEAD` (fallback `GITHUB_SHA`), reads `Cargo.lock` and fixture manifests/files, creates `artifacts/`, and writes `artifacts/vv_report.json` and `artifacts/vv_report.md`.
- `generate_stage*_fixtures`: Reads/updates `test/fixtures/meshes/manifest.json`, writes `<name>.json.gz` fixtures into `test/fixtures/meshes/`, prints progress to stdout, and when `--emit-warp3d-deck` / `--emit-warp3d-decks <dir>` is passed, creates `<dir>` and writes WARP3D `.inp` decks (plus `procedural_hashes.json` in `stage3b1`).

## Verification
- Run: `cargo check -p fracture_engine --examples --locked --message-format=short`
- Report regeneration: `cargo run -p fracture_engine --release --locked --example vv_report`
