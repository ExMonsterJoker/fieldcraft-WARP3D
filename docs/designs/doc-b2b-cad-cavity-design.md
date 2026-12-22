# Stage B2b: Layer 1 CAD Cavity Subtraction & User Curve Wiring

*   **Author:** Aris Akbar Prabowo (`ExMonsterJoker`)
*   **Status:** Draft (Goldfish review resolved)
*   **Date:** 2026-12-22
*   **Repository / Baseline:** `ExMonsterJoker/fieldcraft-WARP3D` (`warp3d/develop` @ `eda21877`, Stage B2a present)

## Overview

Stage B2b extends Stage B2a's curve-swept `Hex20`/`Hex20R` crack-block engine so engineers can insert a planar crack block into an **uncut** 3D CAD solid without manually cutting a pocket first.

The workflow separates geometry editing from meshing across three explicit commands:

1.  **`geometry.crack_cavity`** subtracts a stepped two-tier extruded planar Fracture Affected Zone (FAZ) cavity from an unpartitioned host solid using `solidcraft_kernel::extrude` + union-then-cut (`BoolOp::Union` of Cut 1 and Cut 2, then `BoolOp::Cut`). It tags cavity tie walls `crack_cavity:<prefix>*` and wake slit walls `crack_wake_pos:<prefix>` / `crack_wake_neg:<prefix>`, preserves surviving host face names, and persists one `CrackCavityRecord` in `Model` (containing canonical SI inputs plus compiled `G1` biarc segments and analytic wall descriptors).
2.  **`mesh.tet.generate`** meshes the cut host solid with `Tet10` elements using FieldCraft's standard sizing and seeding workflow.
3.  **`mesh.crack_block`** binds to the recorded cavity by `prefix` with zero parameter re-entry. It keeps the inner `J`-integral spider-web rings circular (`r_core ∈ [0.70, 0.75] * r_box`), adds a conformal outer `Hex20` transition ring (`n_trans >= 2`) mapped to the cavity's exact `AnalyticSurface` descriptors, and couples the cavity tie walls with `tie_cb_ci` at `max g_0 / h_min <= 2e-5`.

`FORMAT_VERSION = 7`, `templates.rs`, `mesh.crack`, and Stage B2a's standalone/pre-cut `cavity_face` mode remain unchanged.

## Glossary & Bounds

| Term / Constant | Definition / Value |
| :--- | :--- |
| `SMLib` | SolidCraft's underlying B-Rep geometry kernel wrapped by `solidcraft_kernel`. |
| `Stage B2a` / `B2.1` / `Stage B3` | `B2a`: existing curve-swept crack-block baseline on pre-cut cavities; `B2.1`: API 579-2 Ex 9.11 acceptance benchmark; `B3`: future partitioned/midsurfaced hosts and propagation. |
| `tie_cb_ci` | Mortar tie coupling between the crack-block outer boundary (`cb`) and the cut host cavity interior walls (`ci`). |
| `g_0 / h_min` | Ratio of maximum normal gap (`max_normal_gap`) at a tied node to the minimum local element edge length `h_min`. |
| `r_tube` / `r_box` | `r_tube`: legacy B2a circular crack-tube radius (`0.05 * min(a, t)`). `r_box`: cavity-mode box half-width replacing `r_tube` for stepped cavity cutting (`min(0.20 * min(a, t), 0.45 * R_min)` for constructors; `min(0.10 * total_arc_length, 0.45 * R_min)` for `Points`). |
| `ε_slit` | Wake slit half-thickness (`±ε_slit` normal to the crack plane), default `0.025 * r_box`. |
| `δ_out` (`delta_out`) | Outward tangent extension length past the breakout footprint for open-curve wake closure. |
| `d_buf` | Buffer thickness between the outer halo ring (`radii[halo_rings]`) and the cavity tie wall (`r_box - radii[halo_rings]`), checked against `h_host` in `mesh.crack_block`. |
| `halo_rings` / `radii[halo_rings]` | Number of outer crack-tube radial rings around the `J`-integral core (`2` in B2a) and the outer radius of that ring. |
| `p_crack` | Internal crack-face pressure load applied to exposed `crack_wake_{pos,neg}:<prefix>` faces. |
| `weld_distance` | Vertex-merging tolerance used by the kernel/mesher on the host body's bounding box. |
| `tol_kernel` | Underlying B-Rep kernel geometric tolerance for surface equality and boolean operations. |
| `+b` wake side | Direction along the in-plane vector pointing from the crack front into the open wake (away from the uncracked ligament) in the crack-plane basis (`plane_origin`, `plane_u`, `plane_v`, `plane_normal`). |
| `breakout footprint` / `F_other ∪ E_other` | Curve intersection footprint on the host boundary; `F_other` = all non-breakout host faces, `E_other` = dihedral/fillet edges bordering `F_other`. |
| `j = 0..n_t` | Circumferential station index around the outer crack-block box transition ring (`j = 0` and `j = n_t` sit at the upper/lower rear-wall wake seam corners). |
| `datum::partitioned()` | Engine helper (`crates/engine/src/cmd/datum.rs:488`) that replays `Design` transformations from `Model`. |
| `MAX_CRACK_CURVE_POINTS` | `512` — maximum input vertices for `CrackCurveInput::Points` (distinct from `fluid_zones.rs::MAX_CURVE_POINTS = 1000`). |
| `MAX_BIARC_SEGMENTS` | `128` — maximum compiled `BiarcSeg2` segments per cavity, bounding adaptive subdivision and cutter face count. |
| `MAX_CRACK_CAVITIES` | Reuses `model::MAX_DEFINITIONS` (same cap as `Model::crack_blocks` in `crates/model/src/crack_block.rs:135`). |

## The Problem

Auditing the Stage B2b hypothesis against `warp3d/develop` @ `eda21877` surfaced seven concrete defects and contradictions in the existing codebase:

1.  **`ε_slit` clamp panic hazard (`min > max`):** [crack_block.rs:921](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/cmd/crack_block.rs#L921) sets `default_r_tube = (0.05 * a.min(t)).max(1.0e-5)`. On API 579-2 Ex 9.11 (`a = 10 mm, t = 25 mm`), `r_box = 0.5 mm`, giving `0.025 * r_box = 12.5 µm` and an upper clamp bound of `0.05 * r_box = 25 µm`. If `weld_distance > 2.5 µm` on a `~1000 mm` nozzle bounding box, `max(10 * weld_distance, 0.01 * r_box) > 0.05 * r_box` and `f64::clamp` panics.
2.  **`partition.rs::same_surface` tolerance over-matches cavity walls:** [partition.rs:46,316,389-416](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/partition.rs#L46) computes `tol = (MATCH_TOLERANCE * size).max(1e-4)` = `2.0 mm` on a `1000 mm` nozzle (`4×` `r_box = 0.5 mm`, `160×` `ε_slit = 12.5 µm`). It conflates opposite cavity walls and parallel host planes within `2.0 mm`, and line 507 falls back silently to `parent.nearest(p, |_| true)`.
3.  **Dual-buffer invariant vs. `wasm32` `50_000`-element ceiling:** [envelope.rs:8-10,72-76](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/envelope.rs#L8) enforces `MIN_DUAL_BUFFER_RINGS = 2` and `d_buf >= 1.0 * h_host`, with `halo_rings = 2` hardcoded at [crack_block.rs:934](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/cmd/crack_block.rs#L934). With `default_r_tube = 0.05 * a = 0.5 mm`, only `0.125 mm` remains outside `r_core`, blowing `MAX_CRACK_ELEMENTS_WASM = 50_000` ([crack/mod.rs:48](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/mod.rs#L48)).
4.  **Single-surface coupling in `block.rs` and `cmd/crack_block.rs`:** [block.rs:47,255-302,328-425](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/block.rs#L47) stores singular `cavity_surface: Option<AnalyticSurface>` and projects all outer nodes onto it. [crack_block.rs:1036-1053](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/cmd/crack_block.rs#L1036) builds one tie (`<prefix>_cavity_tie`) against one `cavity_face`.
5.  **Unit-frame contradiction:** [units.rs:186](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/units.rs#L186) places `"mesh.crack_block"` in `SI_MESH` (`Frame::Si`), while [units.rs:192](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/units.rs#L192) defaults all `"geometry.*"` commands to `Frame::Geometry` (display length, e.g. mm on SolidCraft models). Both `geometry.crack_cavity` and `geometry.crack_cavity.delete` must be added to `SI_MESH` so bare numbers resolve as SI metres while tagged unit strings parse via `units::read`.
6.  **`Design` replay, snapshot reuse, error tags, and journal allowlists:** [design.rs:21-51](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/design.rs#L21) lacks a `cavity_cuts` field and reusable snapshot; [virtual_faces.rs:62-64](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/virtual_faces.rs#L62) hardcodes `["partition ", "midsurface ", "merge ", "split "]`; [progress.rs:185-245](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/progress.rs#L185) hardcodes command allowlists in `mesh_outdated()` and `crack_block_outdated()`.
7.  **Constant collision and missing witness telemetry:** `MAX_CURVE_POINTS` already exists in [fluid_zones.rs:49](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/model/src/fluid_zones.rs#L49) (`1000`, fan curves). [tie.rs:112-131](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/solver/src/tie.rs#L112) (`TieStats`) lacks worst-node `(face, node_id, xyz, g_0, h_min)` witness fields, preventing [native_fracture.rs:297-424](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/native_fracture.rs#L297) (`gate_crack_block_ties`) from attributing failures to specific cavity walls.

## Goals

*   Pass the Task 0 `crates/geometry` SMLib verification gate validating `Seg2::Arc` + union-then-cut (`BoolOp::Union` then `BoolOp::Cut`) + cutter-local face tagging (matching negated outward normals on subtracted `Plane` faces) on the 5 mm filleted API 579-2 Ex 9.11 crotch before starting full implementation.
*   Ship `geometry.crack_cavity` and `geometry.crack_cavity.delete` (registered in `SI_MESH` for `Frame::Si`) using a stepped two-tier extruded cutter (`Cut 1` biarc FAZ + `Cut 2` overlapped `±ε_slit` wake slit), geometry-local `min_slit <= max_slit` checks, bounded `δ_out` using `F_other ∪ E_other`, cutter-local-tolerance face tagging (`crack_cavity:<prefix>*`, `crack_wake_{pos,neg}:<prefix>`), and a persistent-name post-boolean topology guard.
*   Keep L0 `fieldcraft-model` pure data + validation (`CrackCavityRecord`, `CrackCurveInput`, `BiarcSeg2`, `CavityWallDescriptor`, `CavityFingerprint`) and keep all spline fitting, planarity/curvature checks, wake-polygon closure, and `G1` biarc compilation in L1 `crates/mesh/src/crack/`.
*   Ship `full_box_sector_split` (`n_sectors % 4 == 0 && >= 8`, scoped to cavity-conformal mode), a multi-surface conformal outer `Hex20` transition ring (`n_trans >= 2`) with biarc-knot axial pinning and `±ε_slit` rear seam corner offsets, and keep inner `r_core` unchanged and Bernstein-certified.
*   Support inline JSON `curve: { kind: "points", ... }` capped by `MAX_CRACK_CURVE_POINTS = 512` and `MAX_BIARC_SEGMENTS = 128`, with `units::read` parsing for tagged unit strings and bare numbers in SI meters.
*   Drive `Design` replay from `Model` at `source -> partitioned -> cavity_cut -> midsurfaced -> merged -> split` with a single-entry `Arc` snapshot mirroring `Design::built`, `"cavity_cut "` in `virtual_faces::derived()`, `progress.rs` invalidation, candidate-only `replace: true` rollback, `d_buf >= h_host` validation in `mesh.crack_block`, and `cavity_fingerprint` staleness checks.
*   Extend `TieStats` / `pair_ties` in `crates/solver/src/tie.rs` with worst-node witness fields for `gate_crack_block_ties()` attribution.
*   Pass the uncut-solid API 579-2 Ex 9.11 acceptance gate: `<= 3.0%` `K_I` error, `<= 1.5%` ring spread, zero inverted Bernstein wedges, `max g_0 / h_min <= 2e-5`, `untied = 0`, `cargo xtask layers`, `cargo xtask unit-factors`, and `wasm32-unknown-unknown` check passes.

## Non-Goals

*   Modifying `FORMAT_VERSION = 7`, `templates.rs`, `mesh.crack`, or existing B2a `n_sectors >= 4` / single-face `cavity_face` behavior.
*   Cavity subtraction on already-partitioned or midsurfaced host bodies (returns an error until Stage B3).
*   Non-planar or 3D kinked/twisted crack fronts.
*   Automatic crack propagation or incremental remeshing (Stage B3+).
*   GUI curve pickers, viewport gizmos, or interactive CAD edge picking.
*   Crease-conformal `Hex20` snapping into 3D fillet creases.
*   Overlapping multi-front cavities on the same body (disjoint cavities are allowed; overlapping ones return an error).
*   Backward compatibility of B2b v7 files *containing* `crack_cavities` / `cavity_faces` with pre-B2b v7 binaries (pre-B2b v7 files load unchanged, and B2b files without cavities serialize identically to pre-B2b v7 via `skip_serializing_if`; only files carrying the new fields are rejected by pre-B2b v7 binaries due to `#[serde(deny_unknown_fields)]`).

## Open Questions

All architectural decisions are locked:

*   Command surface: `geometry.crack_cavity` / `geometry.crack_cavity.delete` → `mesh.tet.generate` → `mesh.crack_block` (prefix-bound).
*   L0/L1 boundary: pure data in L0 `crates/model`, spline/biarc compiler in L1 `crates/mesh`.
*   Wake closure, cavity-mode `r_box` sizing, `d_clear` / `delta_out` bounds, `FORMAT_VERSION = 7` retention, and `Frame::Si` / `units::read` handling are all locked.

One pre-implementation gate remains:

*   **Task 0 SMLib Spike (resolved → Contingency B locked):** SolidCraft v0.65.0 exposes `BoolOp::Cut` (not `BoolOp::Subtract`) and `Plane { origin, x, y }` (no `Plane::from_axes`). Subtracted cutter `Plane` faces carry **negated** outward normals (`dot(n1, n2) < -(1 - SAME_DIR)`). Sequential `Cut 1 → Cut 2` failed in SMLib on the 5 mm filleted Ex 9.11 crotch for both biarc (`SmApiBoolean: missed intersection`) and 32-segment polyline (`no radial sector lies between the faces`) cutters. **Contingency B (`Seg2::Arc` union-then-cut: `BoolOp::Union(c1, c2)` then `BoolOp::Cut(host, union)`)** succeeded with `validity=[]`, `shells=1`, and `unmatched=0` and is locked as the primary path.
*   **Task 0 Contingency (polyline):** If `Seg2::Arc` fails on any future geometry, fall back to a polyline approximation within `1e-3 * r_box` **and lock `Hex20` longitudinal stations to the polygon vertices (increasing element count vs. biarcs) to keep `max g_0 / h_min <= 2e-5`**.

## Critical User Journeys (CUJs)

### CUJ 1: Uncut-Solid API 579-2 Ex 9.11 Nozzle–Cylinder Crotch

*   **Given**: An uncut, unpartitioned SolidCraft nozzle–cylinder solid (`R_m = 500 mm, T = 25 mm, r_m = 250 mm, t_n = 20 mm`, `5 mm` inner / `10 mm` outer fillets) under internal pressure loading with symmetry BCs tagged on host faces (compared against API 579-2 Ex 9.11's published reference `K_I`).
*   **When**: The user runs `geometry.crack_cavity` (prefix `"c1"`, `quarter_elliptical_corner`, `a = 10 mm, c = 20 mm`), then `mesh.tet.generate`, then `mesh.crack_block` (`prefix: "c1"`).
*   **Then**: `geometry.crack_cavity` executes union-then-cut (`BoolOp::Union(c1, c2)` then `BoolOp::Cut`), tags `crack_cavity:c1*` and `crack_wake_{pos,neg}:c1`, preserves host face names, and persists `CrackCavityRecord`. `mesh.crack_block` binds by prefix, checks `d_buf >= h_host` and `cavity_fingerprint` freshness, emits a conformal outer `Hex20` transition ring with zero inverted Bernstein wedges, ties `crack_cavity:c1*` with `max g_0 / h_min <= 2e-5` and `untied = 0`, and solves Ex 9.11 within `<= 3.0%` `K_I` error and `<= 1.5%` ring spread.

### CUJ 2: Inline `curve: { kind: "points" }` with Wake Closure

*   **Given**: An uncut solid and an array of 3D front coordinates (with optional tagged unit strings such as `"10 mm"` and optional `start_tangent` / `end_tangent` or `wake_polygon`).
*   **When**: The user calls `geometry.crack_cavity` with `curve: { kind: "points", points: [...] }`.
*   **Then**: `crates/mesh` converts inputs to SI meters, checks `len <= MAX_CRACK_CURVE_POINTS` (`512`), fits a straight segment (2 or collinear points) or smooth cubic spline (`>= 3` non-collinear points), validates planarity (`1e-4 * L`), curvature (`r_box < 0.5 * R_min`), and 2D self-intersection, closes the wake polygon (interior loop for closed curves; `δ_out`-extended tangents + mouth chord on the `+b` side for open curves, or validated `wake_polygon`), compiles `Vec<BiarcSeg2>` (`<= MAX_BIARC_SEGMENTS = 128`), and cuts the cavity.

### CUJ 3: Atomic `replace: true`, `delete`, and Save/Reopen Replay

*   **Given**: A model with an existing cavity `"c1"`, host `Tet10` mesh, and crack block `"c1"`.
*   **When**: The user calls `geometry.crack_cavity` with `replace: true` using parameters that fail `min_slit <= max_slit` or boolean subtraction; or calls `geometry.crack_cavity.delete`; or saves and reopens the `.fieldcraft` v7 file.
*   **Then**: A failing `replace: true` leaves both `Design` and `Model` unchanged (only the candidate `Shape`, `CavityCutReport`, and `CrackCavityRecord` are staged before swapping). `geometry.crack_cavity.delete` removes the `CrackCavityRecord`, triggers `Design` recut from snapshot/source, and marks dependent meshes outdated in `progress.rs`. Save/reopen replays union-then-cut directly from the persisted `BiarcSeg2` list without re-fitting splines.

### CUJ 4: Legacy Stage B2a Compatibility

*   **Given**: A pre-cut solid with a single analytic `cavity_face` and a B2a command or test using `n_sectors: 6`.
*   **When**: The user runs `mesh.crack_block` with `cavity_face` (no `CrackCavityRecord` bound).
*   **Then**: The existing B2a single-surface path runs unchanged, accepting even `n_sectors >= 4`, emitting `<prefix>_cavity_tie`, and keeping `templates.rs`, `mesh.crack`, and `legacy_generate_crack_mesh_is_bit_for_bit_preserved()` untouched.

## Technical Plan (Architecture)

```text
+-----------------------------------------------------------------------+
| L6 crates/engine                                                      |
|   geometry.crack_cavity / geometry.crack_cavity.delete (SI_MESH)      |
|   mesh.crack_block (prefix-bound OR legacy B2a cavity_face)           |
|   progress.rs (outdated allowlists) | native_fracture.rs (tie gate)   |
+-------------------+---------------------------+-----------------------+
                    | compile once              | bind by prefix
                    v                           v
+----------------------------------+  +----------------------------------+
| L1 crates/mesh/src/crack/        |  | L1 crates/geometry/src/          |
|   biarc.rs (spline, G1 biarc,    |  |   cavity.rs (union-then-cut,     |
|     wake closure, validation)    |  |     cutter-local face tagging,   |
|   tube.rs (full_box_sector_split)|  |     d_clear, topology guard)     |
|   block.rs (multi-surface ring,  |  |   design.rs (cavity_cuts slot +  |
|     biarc-knot axial pinning)    |  |     1-entry Arc snapshot)        |
+-------------------+--------------+  +-------------------+--------------+
                    |                                     |
                    +------------------+------------------+
                                       v
                    +-------------------------------------+
                    | L0 crates/model/src/crack_block.rs  |
                    |   CrackCavityRecord (pure data)     |
                    |   CrackCurveInput, BiarcSeg2        |
                    |   CavityWallDescriptor, Fingerprint |
                    |   CrackBlockRecord.cavity_faces     |
                    +-------------------------------------+
                                       |
                                       v
                    +-------------------------------------+
                    | L2 crates/solver/src/tie.rs         |
                    |   TieStats worst-node witness       |
                    +-------------------------------------+
```

### 1. L0 Schema (`crates/model/src/crack_block.rs`)

Keep `FORMAT_VERSION = 7` using additive `#[serde(default, skip_serializing_if = "...")]` fields. All values stored in SI meters.

*   **`MAX_CRACK_CURVE_POINTS`:** `512` (distinct from `fluid_zones.rs::MAX_CURVE_POINTS = 1000`).
*   **`MAX_BIARC_SEGMENTS`:** `128` (bounds adaptive subdivision and cutter face count).
*   **`CrackCurveInput`:** Canonical SI input enum (`Constructor { kind, a, c, t, point, tangent, crack_normal }` or `Points { points: Vec<[f64; 3]>, start_tangent: Option<[f64; 3]>, end_tangent: Option<[f64; 3]>, closed: bool, wake_polygon: Option<Vec<[f64; 2]>> }`).
*   **`BiarcSeg2`:** Planar `G1` segment in the crack plane basis (`Line { start: [f64; 2], end: [f64; 2], s0: f64, s1: f64 }` or `Arc { start: [f64; 2], end: [f64; 2], center: [f64; 2], radius: f64, sweep_rad: f64, s0: f64, s1: f64 }`). `biarcs` is the authoritative replay geometry; `curve_input` is provenance only.
*   **`CavityWallDescriptor`:** Pure L0 data record pairing a cutter face label (`crack_cavity:<prefix>:<span_id>:<side>` or `crack_wake_{pos,neg}:<prefix>`) with its station span `[s0, s1]` and geometry enum: `Plane { origin: [f64; 3], normal: [f64; 3] }` or `Cylinder { axis_origin: [f64; 3], axis_dir: [f64; 3], radius: f64 }`.
*   **`CavityFingerprint`:** `{ volume_delta: f64, cavity_face_count: usize, wake_face_count: usize, surface_checksum: u64 }`.
*   **`CrackCavityRecord`:** Stored in `Model::crack_cavities: Vec<CrackCavityRecord>` (sorted by `prefix`, capped at `model::MAX_DEFINITIONS`, `#[serde(default, skip_serializing_if = "Vec::is_empty")]`). Fields: `prefix`, `host_body`, `plane_origin`, `plane_u`, `plane_v`, `plane_normal`, `curve_input`, `biarcs: Vec<BiarcSeg2>`, `r_box`, `eps_slit`, `delta_out`, `d_buf`, `wake_polygon: Vec<[f64; 2]>`, `wall_descriptors: Vec<CavityWallDescriptor>`, `fingerprint: CavityFingerprint`.
*   **`CrackBlockRecord`:** Keep singular `cavity_face: String` intact for B2a compatibility ([crack_block.rs:91-99](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/model/src/crack_block.rs#L91)) and add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub cavity_faces: Vec<String>` plus `#[serde(default, skip_serializing_if = "Option::is_none")] pub cavity_fingerprint: Option<CavityFingerprint>`, accessed via `resolved_cavity_faces()`.

### 2. L1 Curve & Biarc Compiler + Conformal `Hex20` Ring (`crates/mesh/src/crack/`)

*   **New `crates/mesh/src/crack/biarc.rs`:**
    *   Accepts SI `CrackCurveInput` (or analytic constructor curve).
    *   Projects points and optional `start_tangent` / `end_tangent` onto the fitted plane via `build_plane_basis` ([curves.rs:83-94](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/curves.rs#L83)).
    *   Treats 2 or collinear points as a straight segment and `>= 3` non-collinear points as a smooth `C1`/`C2` cubic spline.
    *   Validates dense sub-sampled planarity (`<= 1e-4 * total_length`), minimum radius of curvature (`r_box < 0.5 * R_min`), and 2D segment–segment self-intersection before spline fitting and after biarc offsetting.
    *   Compiles `G1` biarc centerline `Vec<BiarcSeg2>` (capped at `MAX_BIARC_SEGMENTS = 128`) with provisional, spike-validated radial deviation `<= 1e-3 * r_box` and angular step `Δθ <= 22.5°`, recording knot arc-lengths `{s_k}` and exact analytic wall descriptors (`Plane`/`Cylinder` only).
    *   Builds the 2D wake polygon: closed loop → interior of closed biarc; open curve → `+b` wake side closed via `δ_out`-extended end tangents + mouth chord, returning an error if self-intersecting or re-entering the host ligament, or replaced by validated `wake_polygon`.
*   **Cavity-mode sizing (no panicking `clamp`):**
    *   Default `r_box = min(0.20 * min(a, t), 0.45 * R_min)` for constructors (`2.0 mm` on Ex 9.11 → `ε_slit = 0.025 * r_box = 50 µm`, `d_buf = r_box - radii[halo_rings] ≈ 1.85 mm`), and `r_box = min(0.10 * total_arc_length, 0.45 * R_min)` for `CrackCurveInput::Points` when `r_box_override` is `None`.
    *   Replace `f64::clamp` with an explicit check: `min_slit = max(10 * weld_distance, 0.01 * r_box)`, `max_slit = 0.05 * r_box`; return `cavity_cutter` error if `min_slit > max_slit`. Persist `d_buf` on `CrackCavityRecord` and check `d_buf >= h_host` in `mesh.crack_block` once the host mesh exists.
*   **`crates/mesh/src/crack/tube.rs`:**
    *   Add `full_box_sector_split(n_sectors: usize)` requiring `n_sectors >= 8 && n_sectors % 4 == 0`, scoped strictly to cavity-conformal mode so existing B2a `n_sectors >= 4` (including tests at `n_sectors: 6`) remains intact.
*   **`crates/mesh/src/crack/block.rs`:**
    *   Add optional multi-surface cavity target table keyed by `(station_span, box_face)` while preserving `cavity_surface: Option<AnalyticSurface>` for B2a.
    *   Lock longitudinal stations to biarc knot arc-lengths `{s_k}` (or polygon vertices under the Task 0 polyline fallback).
    *   Keep inner circular `J`-integral core inside `r_core ∈ [0.70, 0.75] * r_box` unchanged so `certify_collapsed_hex20_wedge` ([jacobian.rs:629](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/quality/jacobian.rs#L629)) and outer `element_validity(ElementKind::Hex20, ...)` ([block.rs:758](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/block.rs#L758)) remain decoupled.
    *   Build `n_trans >= 2` linear transfinite transition rings to the cavity box walls. Offset rear-wall seam corners at `j = 0` and `j = n_t` to `(+r_box, ±ε_slit)` (provisional, spike-validated ~`5.7°` wedge tilt at `ε_slit = 0.025 * r_box`, `r_core = 0.75 * r_box`), using straight-chord mid-sides on flat cap/seam faces.
    *   In `morph_outer_shell_and_project_midsides` ([block.rs:328-425](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/mesh/src/crack/block.rs#L328)), pin axial coordinates at biarc knot planes `{s_k}` so `relax::strong::morph()` cannot slide tie nodes across vertical cutter seams.

### 3. L1 Stepped Cutter & `Design` Replay (`crates/geometry/src/`)

*   **New `crates/geometry/src/cavity.rs`:**
    *   Takes compiled `BiarcSeg2` segments, `wake_polygon`, plane basis (`Plane { origin, x, y }`), `r_box`, `eps_slit`, and `delta_out` (zero spline fitting in `crates/geometry`). Wrap all `solidcraft_kernel::extrude` and `BoolOp::Union`/`BoolOp::Cut` calls in `solidcraft_kernel::guard`.
    *   **Pre-check (`d_clear` & `delta_out`):** Compute minimum 3D distance from the un-oversized breakout footprint (sampled at `<= 0.1 * r_box`) to `F_other ∪ E_other`, plus `r_fillet_min` over `Cylinder`/`Torus` faces in `F_other` within `2 * r_box`. Enforce the locked rule: `delta_out = min(0.5 * r_box, 0.35 * d_clear, 0.25 * r_fillet_min) >= max(0.15 * r_box, 10 * tol_kernel)` (return `cavity_cutter` error if violated).
    *   **Cut 1 (FAZ strip) + Cut 2 (Wake slit) → Union-then-Cut:** Offset the `G1` biarc centerline analytically by `±r_box` (`Seg2::Arc`/`Seg2::Line`) and extrude `±r_box` along `±plane_normal` via guarded `solidcraft_kernel::extrude`. Overlap the 2D `wake_polygon` by a provisional, spike-validated `0.25 * r_box` into Cut 1 (avoiding coplanar seam faces and `2 * ε_slit` vertical sliver walls) and extrude `±ε_slit`. Combine with guarded `BoolOp::Union(cut1, cut2)` and subtract once from the host with guarded `BoolOp::Cut(host, union)`.
    *   **Cutter-local face tagging:** Match post-boolean faces exclusively against the cutter's `FaceSurface` set using provisional, spike-validated `tol = min(0.1 * ε_slit, 1e-4 * r_box).max(tol_kernel)` and **strict negated-normal `Plane` matching (`dot(n1, n2) < -(1 - SAME_DIR)`)**, since subtracting the cutter solid flips its outward normals inside-out into cavity walls. Disable silent `nearest(|_| true)` fallback; return an error with face index, area-weighted centroid, `FaceSurface` variant, and distance to nearest host face. Tag tied walls `crack_cavity:<prefix>*` (`#k` when split) and wake walls `crack_wake_pos:<prefix>` / `crack_wake_neg:<prefix>`, emitting a structured `face_naming_diff` in `CavityCutReport`. Enforce strict boundary matching (`crack_cavity:<prefix>` or `crack_cavity:<prefix>#<digits>`) to avoid prefix collisions (`c1` vs. `c10`).
    *   **Post-boolean topology guard:** Match trimmed host faces by persistent base name + local-tolerance `FaceSurface` equality (handling `#0`/`#1` lexical renumbering from [partition.rs:515-537](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/partition.rs#L515)), not raw face indices. Preserve [step_export.rs:26-60](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/step_export.rs#L26) invariants (`shape.cuts.is_empty()` and 1:1 `shape.face_map`).
*   **`crates/geometry/src/design.rs`:**
    *   Add `cavity_cuts: Vec<CavityCutReport>` and a single-entry `Arc<Option<(u64, Vec<Shape>, Vec<CavityCutReport>)>>` snapshot mirroring `Design::built` ([design.rs:48-50](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/design.rs#L48)), keyed by a deterministic FNV-1a 64-bit digest of `(source, partitions, cavity_cuts)` (never `std::collections::hash_map::DefaultHasher`).
    *   Execute `Design` replay at `source -> partitioned -> cavity_cut -> midsurfaced -> merged -> split`. Return an error if the target body already has active partitions or midsurfaces (deferred to Stage B3).
*   **`crates/geometry/src/virtual_faces.rs`:**
    *   Append `"cavity_cut "` to the existing slice check in `derived()` ([virtual_faces.rs:62-64](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/geometry/src/virtual_faces.rs#L62)).

### 4. L2 Solver Tie Diagnostics (`crates/solver/src/tie.rs`)

*   Extend `TieStats` ([tie.rs:112-131](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/solver/src/tie.rs#L112)) with optional worst-node witness fields: `worst_normal_gap_node: Option<u32>`, `worst_normal_gap_xyz: Option<[f64; 3]>`, `worst_normal_gap_face: Option<u32>`, and `worst_normal_gap_h_min: Option<f64>`.
*   Record these during `pair_ties` ([tie.rs:196](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/solver/src/tie.rs#L196)) whenever `max_normal_gap` updates, with zero behavioral change to constraint assembly.

### 5. L6 Commands, Units, Invalidation & Pre-Solve Gate (`crates/engine/`)

*   **`crates/engine/src/units.rs`:**
    *   Add `"geometry.crack_cavity"` and `"geometry.crack_cavity.delete"` to `SI_MESH` ([units.rs:174-187](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/units.rs#L174)) so bare numbers resolve as SI metres while tagged unit strings parse via `units::read`.
*   **New `crates/engine/src/cmd/crack_cavity.rs`:**
    *   `geometry.crack_cavity`: parses constructor or `curve: { kind: "points", ... }` using `units::read`. Calls `crates/mesh::crack::biarc` to compile and validate, runs `crates/geometry::cavity` on only the candidate `Shape`, `CavityCutReport`, and `CrackCavityRecord`, checks `min_slit <= max_slit` and `delta_out` bounds, and swaps into `Design` + `Model` only on success (`Session::execute` guards panic rollback). Returns `CavityCutReport`, `face_naming_diff`, `min_fillet_clearance`, and `cavity_fingerprint`.
    *   `geometry.crack_cavity.delete`: removes `CrackCavityRecord` by `prefix`, recuts `Design` from snapshot/source, and returns cleared/outdated status.
    *   Errors use `EngineError::invalid(path, "<stage>: ...")` with canonical stage prefix strings (`curve_validation`, `cavity_cutter`, `cavity_subtract`, `cavity_face_naming`, `host_surface_check`, `host_tet10_mesh`, `crack_block_hex20`, `tie_pairing`).
*   **`crates/engine/src/cmd/crack_block.rs`:**
    *   Keep `"mesh.crack_block"` in `Frame::Si` ([units.rs:186](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/units.rs#L186)) and parse tagged unit strings via `units::read`.
    *   When `prefix` matches a `CrackCavityRecord` in `Model`, bind automatically to its `biarcs`, `r_box`, `eps_slit`, `d_buf`, `wall_descriptors`, and `cavity_fingerprint`.
    *   **Pre-generation checks (in order):** (1) verify `host_body` mesh matches the current `Design` / `cavity_fingerprint` (failing with `host_surface_check` / `host_tet10_mesh` if `replace: true` ran without re-running `mesh.tet.generate`), (2) verify `d_buf >= h_host`, and (3) verify combined element budget (`host_elements + crack_block_elements <= session_limit`).
    *   Create a single `<prefix>_cavity_tie` spanning all `crack_cavity:<prefix>*` faces (excluding `crack_wake_{pos,neg}:<prefix>`, which are exposed for `p_crack`).
    *   Preserve B2a's standalone / `cavity_face` mode unchanged when no `CrackCavityRecord` matches `prefix`.
*   **`crates/engine/src/progress.rs`:**
    *   Register `"geometry.crack_cavity"` and `"geometry.crack_cavity.delete"` in `mesh_outdated()` and `crack_block_outdated()` ([progress.rs:185-245](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/progress.rs#L185)) parallel to `"geometry.partition"`.
*   **`crates/engine/src/native_fracture.rs`:**
    *   Update `gate_crack_block_ties` ([native_fracture.rs:297-424](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/native_fracture.rs#L297)) to include worst-node `(face, node_id, xyz, g_0, h_min, g_0 / h_min)` from `TieStats` in failure messages and info diagnostics.

## Alternatives Considered

### Alternative A: Single-command `mesh.crack_block` with `cut_cavity: true` auto-remesh

*   **Pros:** One-call UX and single-transaction rollback across `Design`, host mesh, and crack block.
*   **Cons:** Couples `mesh.crack_block` to `mesh.tet.generate` sizing options and breaks FieldCraft's standard geometry-then-mesh workflow; hides host remeshing when users want local face seeds on cavity walls.
*   **Reason for Rejection:** Explicit `geometry.crack_cavity` / `geometry.crack_cavity.delete` → `mesh.tet.generate` → `mesh.crack_block` keeps geometry and meshing separated.

### Alternative B: Canonical `geometry.crack_cavity` + optional `cut_cavity: true` shorthand in `mesh.crack_block`

*   **Pros:** Supports both step-by-step and single-call scripting.
*   **Cons:** Doubles invocation paths and creates schema drift around which command owns `replace: true` rollback.
*   **Reason for Rejection:** One canonical prefix-bound workflow avoids dual invocation paths.

### Alternative C: Put spline/biarc compiler in L0 `fieldcraft-model` or a new L0 `crack-math` crate

*   **Pros:** Smaller `CrackCavityRecord` JSON; `crates/geometry` could compile raw curves standalone.
*   **Cons:** Expands L0 `fieldcraft-model` beyond pure data/validation into computational geometry (triggering workspace-wide rebuilds), or adds a new workspace crate and `xtask` layer entry for one ~400-line module.
*   **Reason for Rejection:** Keeps L0 `fieldcraft-model` pure data + validation (`BiarcSeg2` stored directly) and keeps all spline/biarc math in L1 `crates/mesh`.

### Alternative D: Reuse `partition.rs::name_faces()` with tighter `MATCH_TOLERANCE`

*   **Pros:** Fewer lines in `crates/geometry`.
*   **Cons:** `2e-3 * size` is calibrated for macro body partitions; tightening globally risks regressions across partition tests, and `name_faces()` still falls back silently to `nearest(|_| true)`.
*   **Reason for Rejection:** Dedicated cutter-local face classifier with strict normal matching avoids silent fallback.

### Alternative E: Keep `default_r_tube = 0.05 * a` for cavity subtraction

*   **Pros:** Smaller cavity volume.
*   **Cons:** Yields `ε_slit = 12.5 µm` (triggers `weld_distance` clamp inversion) and `d_buf <= 0.15 mm` (exceeds `wasm32` `50_000`-element ceiling).
*   **Reason for Rejection:** Cavity-mode default `r_box = min(0.20 * min(a, t), 0.45 * R_min)` provides adequate `ε_slit` and `d_buf`.

### Alternative F: Enforce `n_sectors % 4 == 0 && n_sectors >= 8` globally

*   **Pros:** Single validation rule in `validate_block_params`.
*   **Cons:** Breaks existing B2a tests at [crack_block.rs:1154,1173](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/engine/src/cmd/crack_block.rs#L1154) that pass `n_sectors: 6`.
*   **Reason for Rejection:** Scoping `full_box_sector_split` to cavity-conformal mode preserves existing B2a behavior.

### Alternative G: FRANC3D-style mesh-level cutting or biarc `Cylinder`+`Torus` swept-tube booleans

*   **Pros:** Avoids flat vertical cavity walls.
*   **Cons:** `solidcraft_kernel` has no pyramid transition element or torus/sweep solid constructor.
*   **Reason for Rejection:** Stepped two-tier extruded cutter (`Plane`/`Cylinder`) + conformal outer `Hex20` transition ring uses existing kernel primitives (`extrude`, `BoolOp::Union`, `BoolOp::Cut`, `Seg2::Arc`), verified by the Task 0 spike.

## Non-Functional Requirements

*   **Zero-Panic Rule:** All new production code in `model`, `mesh`, `geometry`, `solver`, and `engine` carries `#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]` and `unsafe_code = "forbid"`. Replacing `f64::clamp` with explicit `min_slit <= max_slit` validation removes the clamp panic path. All `solidcraft_kernel` calls run inside `solidcraft_kernel::guard`.
*   **Determinism:** Canonical SI storage, sorted `CrackCavityRecord` / `BTreeMap` iteration, deterministic biarc knot stations, FNV-1a snapshot keying, and fixed lexical renumbering must yield bit-identical meshes and ties across platforms.
*   **Performance & `wasm32`:** Single-entry `Arc` snapshot reuse avoids replaying multi-second booleans without unbounded memory growth. Combined element pre-flight checks keep `host_elements + crack_block_elements <= 50_000` on `wasm32-unknown-unknown`.
*   **Serialization Compatibility:** `FORMAT_VERSION` stays `7`. Pre-B2b v7 files load unchanged via `#[serde(default)]`, and B2b files without cavities serialize identically to pre-B2b v7 via `skip_serializing_if`. Only files containing `crack_cavities` / `cavity_faces` are rejected by pre-B2b v7 binaries due to `#[serde(deny_unknown_fields)]` on `CrackBlockRecord` ([crack_block.rs:91](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/crates/model/src/crack_block.rs#L91)).
*   **STEP Export:** The union-then-cut cavity is a real B-Rep `BoolOp::Cut` operation (`shape.cuts.is_empty()`, 1:1 `shape.face_map`), preserving `export_named_step`.

## Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :--- | :--- |
| `Seg2::Arc` or `BoolOp::Cut` fails in `solidcraft_kernel` | Blocks cavity cutting on filleted bodies | Task 0 SMLib spike locked union-then-cut (`BoolOp::Union` + `BoolOp::Cut`); polyline fallback (vertex-locked) remains documented. |
| Pathological user curve explodes cutter faces or element count | `wasm32` OOM / timeout | Hard caps: `MAX_CRACK_CURVE_POINTS = 512`, `MAX_BIARC_SEGMENTS = 128`, `model::MAX_DEFINITIONS`, plus combined `<= 50_000` element check. |
| Stale host mesh after `replace: true` | Invalid tie pairing | `mesh.crack_block` verifies `cavity_fingerprint` and `d_buf >= h_host` before generating the `Hex20` block. |
| `geometry.crack_cavity` reads bare numbers as mm instead of m | 1000× geometry error | Register `"geometry.crack_cavity"` and `"geometry.crack_cavity.delete"` in `SI_MESH` (`crates/engine/src/units.rs`) with unit test. |
| Pre-B2b v7 binary opens a B2b v7 file with cavities | Deserialization rejected | Accepted trade-off documented under `FORMAT_VERSION = 7`; files without cavities remain byte-compatible via `skip_serializing_if`. |

## Additional Resources

*   Prior Stage B2b concepts brief (audited during drafting)
*   Stage B2a design: [doc-b2-curve-swept-crack-block-design.md](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/docs/designs/doc-b2-curve-swept-crack-block-design.md)
*   Stage B1 mortar tie design: [doc-b1-mortar-tie-fracture-design.md](file:///c:/Users/Lenovo/Documents/Claude%20Code/fieldcraft-WARP3D/docs/designs/doc-b1-mortar-tie-fracture-design.md)

## Future Improvements

*   **Stage B3 partitioned/midsurfaced hosts:** Lift the error guard in `Design::cavity_cut` for bodies with active partitions or midsurfaces and enable incremental crack propagation / remeshing.
*   **Interactive UI curve picking:** Add viewport curve/edge picking that emits `geometry.crack_cavity` with `curve: { kind: "points", ... }`.

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 0. Task 0 Spike — `crates/geometry/src/cavity.rs` (test-only spike first)
*   **Type / Scope:** SMLib verification gate (`crates/geometry` unit/integration test).
*   **Proposed Changes:** Construct `BiarcSeg2` directly for the 5 mm filleted API 579-2 Ex 9.11 crotch (quarter- and full-`y`), run `Seg2::Arc` union-then-cut (`BoolOp::Union` + `BoolOp::Cut`), and verify cutter-local face tagging (negated outward normals on subtracted `Plane` faces), `cut2 = 2` wake faces on full-`y`, sliver/aspect metrics, and surviving host face names before implementing Steps 1–10.

#### 1. `crates/model/src/crack_block.rs` & `crates/model/src/lib.rs` (Modify)
*   **Type / Scope:** L0 data model & validation (`FORMAT_VERSION = 7`).
*   **Proposed Changes:** Add `MAX_CRACK_CURVE_POINTS = 512`, `MAX_BIARC_SEGMENTS = 128`, `CrackCurveInput`, `BiarcSeg2`, `CavityWallDescriptor` (`Plane { origin: [f64; 3], normal: [f64; 3] }` / `Cylinder { axis_origin: [f64; 3], axis_dir: [f64; 3], radius: f64 }`), `CavityFingerprint`, and `CrackCavityRecord` with `validate()` (`check_name` on `prefix`, non-empty `host_body`, unit-length orthonormal `plane_u`/`plane_v`/`plane_normal`, `1 <= biarcs.len() <= MAX_BIARC_SEGMENTS`, finite positive `r_box`/`eps_slit`/`delta_out`/`d_buf`). Add `crack_cavities: Vec<CrackCavityRecord>` accessors on `Model` (capped at `MAX_DEFINITIONS`) plus parallel DTO/deserialization/summary touchpoints in `crates/model/src/lib.rs` (lines 397, 535, 693, 773). Add `#[serde(default, skip_serializing_if = "Vec::is_empty")] pub cavity_faces: Vec<String>`, `pub cavity_fingerprint: Option<CavityFingerprint>`, and `resolved_cavity_faces()` on `CrackBlockRecord`.

#### 2. `crates/mesh/src/crack/biarc.rs` (Create) & `crates/mesh/src/crack/mod.rs` (Modify)
*   **Type / Scope:** L1 B-Rep-free curve, spline, wake-closure, and `G1` biarc compiler.
*   **Proposed Changes:** Implement `compile_crack_cavity_curve(input: &CrackCurveInput, r_box_override: Option<f64>, weld_distance: f64) -> Result<CompiledCavityCurve>`, returning `CompiledCavityCurve { plane_origin, plane_u, plane_v, plane_normal, biarcs, knots, wall_descriptors, wake_polygon, r_box, eps_slit, delta_out, d_buf }`. For `Points` with `r_box_override = None`, compute `r_box = min(0.10 * total_arc_length, 0.45 * R_min)`. Enforce `MAX_CRACK_CURVE_POINTS`, `MAX_BIARC_SEGMENTS`, planarity (`1e-4 * L`), curvature (`r_box < 0.5 * R_min`), 2D self-intersection checks, wake polygon closure / override validation, and `min_slit <= max_slit` (no `f64::clamp`). Re-export from `crates/mesh/src/crack/mod.rs`.

#### 3. `crates/mesh/src/crack/tube.rs` (Modify)
*   **Type / Scope:** L1 crack-tube boundary parameterization.
*   **Proposed Changes:** Add `full_box_sector_split(n_sectors: usize) -> Result<(usize, usize)>` enforcing `n_sectors >= 8 && n_sectors % 4 == 0`. Leave existing `sector_split` untouched for B2a.

#### 4. `crates/mesh/src/crack/block.rs` (Modify)
*   **Type / Scope:** L1 conformal outer `Hex20` transition ring & axial pinning.
*   **Proposed Changes:** Add optional multi-surface cavity specification (`Vec<CavityWallDescriptor>`, `biarcs`, `r_core`, `n_trans >= 2`, `eps_slit`) on `CrackBlockParams`. Lock stations to biarc knots `{s_k}` (or polygon vertices under polyline fallback), keep `r_core` unchanged, build `n_trans >= 2` linear transfinite transition rings, offset rear seam corners at `j = 0, n_t` to `(+r_box, ±ε_slit)`, and pin axial coordinates at `{s_k}` inside `morph_outer_shell_and_project_midsides`. Keep B2a `cavity_surface` path intact.

#### 5. `crates/geometry/src/cavity.rs` (Create) & `crates/geometry/src/lib.rs` (Modify)
*   **Type / Scope:** L1 stepped two-tier CAD cutter & cutter-local face classifier.
*   **Proposed Changes:** Implement `apply_cavity_cuts(body: &Shape, spec: &CrackCavityRecord) -> Result<(Shape, CavityCutReport)>` wrapping kernel calls in `solidcraft_kernel::guard`, enforcing `delta_out = min(0.5 * r_box, 0.35 * d_clear, 0.25 * r_fillet_min) >= max(0.15 * r_box, 10 * tol_kernel)`, executing Cut 1 (`±r_box`) and Cut 2 (`0.25 * r_box` overlap, `±ε_slit`), cutter-local face tagging with strict signed `Plane` normals and no `nearest(|_| true)` fallback, and persistent-name post-boolean topology guard. Return `CavityCutReport { prefix, host_body, volume_delta, cavity_faces, wake_faces, min_fillet_clearance, face_naming_diff: { added, split, preserved, missing }, fingerprint }`.

#### 6. `crates/geometry/src/design.rs` & `crates/geometry/src/virtual_faces.rs` (Modify)
*   **Type / Scope:** L1 `Design` replay pipeline & error-stage classification.
*   **Proposed Changes:** Add `cavity_cuts: Vec<CavityCutReport>` and a single-entry `Arc<Option<(u64, Vec<Shape>, Vec<CavityCutReport>)>>` snapshot keyed by a deterministic FNV-1a 64-bit digest of `(source, partitions, cavity_cuts)`. Add `Design::cavity_cut(&self, cavities: &[CrackCavityRecord]) -> Result<Design>` returning an error on bodies with active partitions or midsurfaces. Append `"cavity_cut "` to the slice check in `virtual_faces::derived()`.

#### 7. `crates/solver/src/tie.rs` (Modify)
*   **Type / Scope:** L2 mortar-tie witness telemetry.
*   **Proposed Changes:** Add `worst_normal_gap_{node,xyz,face,h_min}` optional fields to `TieStats` and populate them in `pair_ties` when `max_normal_gap` updates.

#### 8. `crates/engine/src/units.rs` (Modify), `crates/engine/src/cmd/crack_cavity.rs` (Create), `crates/engine/src/cmd/mod.rs` & `crates/engine/src/cmd/datum.rs` (Modify)
*   **Type / Scope:** L6 units, commands & `Design` replay wiring.
*   **Proposed Changes:** Add `"geometry.crack_cavity"` and `"geometry.crack_cavity.delete"` to `SI_MESH` in `crates/engine/src/units.rs`. Register `geometry.crack_cavity` (`{ prefix: String, host_body: String, curve: CrackCurveInput, r_box?: Length, delta_out?: Length, replace?: bool = false }`) and `geometry.crack_cavity.delete` (`{ prefix: String }`) with candidate-only staging on `replace: true` and `EngineError::invalid(path, "<stage>: ...")` prefix strings. Insert `.cavity_cut(model.crack_cavities())?` into `datum::partitioned()` at `source -> partitioned -> cavity_cut -> midsurfaced -> merged -> split`.

#### 9. `crates/engine/src/cmd/crack_block.rs`, `crates/engine/src/progress.rs`, `crates/engine/src/native_fracture.rs` (Modify)
*   **Type / Scope:** L6 prefix binding, invalidation, & pre-solve gate diagnostics.
*   **Proposed Changes:** In `crack_block.rs`, keep `Frame::Si` and parse tagged units via `units::read`; bind by `prefix` to `CrackCavityRecord` without repeating cavity parameters; check `cavity_fingerprint` freshness, `d_buf >= h_host`, and combined element budget in that order; emit a single `<prefix>_cavity_tie` spanning all `crack_cavity:<prefix>*` faces while excluding `crack_wake_{pos,neg}:<prefix>`; preserve B2a `cavity_face` mode. In `progress.rs`, add `geometry.crack_cavity` and `geometry.crack_cavity.delete` to `mesh_outdated()` and `crack_block_outdated()`. In `native_fracture.rs::gate_crack_block_ties`, emit worst-node witness fields from `TieStats`.

#### 10. `docs/features.md` (Regenerate) & Integration Tests
*   **Type / Scope:** Documentation & verification.
*   **Proposed Changes:** Regenerate `docs/features.md` via `fieldcraft-cli features`. Add tests in:
    *   `crates/model/src/crack_block.rs` (`CrackCavityRecord::validate()`, v7 serde round-trip)
    *   `crates/mesh/src/crack/biarc.rs` (`min_slit > max_slit` returns `Err` without panicking, `Points` open/closed/override wake closure, `MAX_BIARC_SEGMENTS`)
    *   `crates/geometry/src/cavity.rs` (`delta_out` bounds, cutter-local tagging, STEP export invariant)
    *   `crates/engine/src/cmd/crack_cavity.rs` (`SI_MESH` bare-number unit test, `replace: true` rollback, `Design` snapshot reuse)
    *   `crates/engine/tests/crack_cavity_ex9_11.rs` (legacy B2a `n_sectors: 6` + uncut-solid API 579-2 Ex 9.11 gate; mark `#[ignore = "heavy: ..."]` if runtime `> 2 s`, with a fast representative test in the trunk gate)

### Verification Plan

All Rust/Cargo commands run strictly inside WSL (`wsl.exe`) with `PATH="$HOME/.cargo/bin:$PATH"`, `CARGO_PROFILE_DEV_DEBUG=0`, `CARGO_PROFILE_TEST_DEBUG=0`, `CARGO_INCREMENTAL=0`, and `CARGO_TARGET_DIR="$HOME/.cache/cargo-targets/slot-4"`.

*   **Task 0 Spike:** `cargo test -p fieldcraft-geometry cavity_spike -- --nocapture`
*   **Crate Checks & Tests:** `cargo test -p fieldcraft-model --lib crack_block && cargo test -p fieldcraft-mesh --lib crack && cargo test -p fieldcraft-geometry --lib cavity && cargo test -p fieldcraft-solver --lib tie && cargo test -p fieldcraft-engine --lib crack`
*   **Static Analysis & Repo Gates:** `cargo clippy -p fieldcraft-model -p fieldcraft-mesh -p fieldcraft-geometry -p fieldcraft-solver -p fieldcraft-engine --all-targets -- -D warnings`, `cargo xtask layers`, `cargo xtask unit-factors`, `cargo xtask wasm` (verifies `wasm32-unknown-unknown` check passes)
*   **Uncut-Solid B2.1 Acceptance Metrics (Ex 9.11):** `cargo test --release -p fieldcraft-engine --test crack_cavity_ex9_11 -- --ignored --nocapture` — `K_I` error `<= 3.0%` vs. published API 579-2 Ex 9.11 reference, ring spread `<= 1.5%`, zero inverted Bernstein wedges, `max g_0 / h_min <= 2e-5`, `untied = 0`.
