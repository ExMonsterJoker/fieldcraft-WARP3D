# Dual Numerical Goldfish Review Prompts (`fieldcraft-WARP3D` Fork)

> **Important (`egm v0.1.1` permissions):** Installed `egm/agents/*.md` files declare no `tools:`
> or `disallowed` fields — Goldfish reviewers inherit the host harness's permissions. Do **not**
> assume Goldfish is mechanically read-only, and do **not** assume it ran live `git grep` on its own.
> The **orchestrator** must run `git grep` for every constant, sign convention, threshold, or
> node-ordering array touched by the diff and paste the live output directly into Prompt B.

Actual repo verification & contract paths (replace generic playbook paths):
- `docs/verification.md`
- `docs/oracle.md`
- `docs/designs/warp3d-vv10-verification-validation.md`
- `crates/fracture_engine/EGM.md`
- `tests/oracle/*`
- `crates/fracture_engine/tests/fixtures/*`
- `fork/fea_ratchets.json`

---

## Prompt A — Plan / OpenSpec Numerical Goldfish (Pre-Implementation)

> **Role:** Adversarial Numerical & Computational Mechanics Reviewer (Goldfish).
> **Task:** Audit this design doc / OpenSpec strictly for mathematical, geometric, and numerical
> flaws — ignore prose polish.
> **Check every item and cite exact sections/formulas:**
>
> 1. **Sign Conventions & Orientation:** Are face normals (`m` outward from solid into crack
>    cavity, `t_i = -p m_i`), crack-front local triads `(e_1, e_2, e_3)`, non-planar `W m_k q_k`,
>    and mortar master/slave signs explicitly defined and consistent across all files?
> 2. **Dimensional Scaling vs. Numerical Safety Floors:** Are all **geometric tolerances**
>    dimensionless or scaled to local element size `h` or crack length `a`? Flag any hardcoded
>    absolute geometric epsilon (e.g. `ave_x2.abs() > 1e-12`, `.max(1.0)` on normalized `E`) or
>    silent numerical clamp disguised as a "panic guard", while distinguishing legitimate
>    dimensionless machine-epsilon safety floors (e.g. `diag.abs() > 1e-20` in natural coords).
> 3. **Degenerate & Boundary Limits:** What happens at `0°`/`90°` free-surface vertices, collapsed
>    quarter-point `Hex20` crack-tip wedges (straight edges `eta = ±1` vs interior ray `eta = 0`,
>    `3x3x3` Gauss `det J`), curved-front `M`-integral curvature terms (`kappa_over_h3`),
>    zero-thickness slits, symmetry-plane + mortar cross-points, and curved quadratic mid-side
>    nodes?
> 4. **Formulation & Reference Parity:** Do stated equations match cited theory (API 579-1 /
>    PTB-14 / WARP3D) without silent shortcuts or straight-chord approximations? Confirm
>    homogeneity preconditions (`verify_homogeneous_domain`) vs. any claimed `C_{ijpq,k}` term,
>    and note `ring_spread_pct` (`assemble.rs:74`) vs. `ring_spread` (`contract.rs:118`).
> 5. **Verification & Planted-Bug Sufficiency:** Does the test plan prove physical invariants,
>    `(m, N, Pa)` vs. `(mm, N, MPa)` unit scaling, fail-loudly invalid-input errors (under
>    `[profile.ci]` / `--release`), and conditioning ratchets (`pcg_iters` paired with
>    `final_rel_residual`) — and name at least one planted-bug check?

---

## Prompt B — Code-Diff Numerical Goldfish (Post-Implementation)

> **Role:** Adversarial Numerical Code-Diff Reviewer (Goldfish).
> **Task:** Audit the `git diff` (and pasted live `git grep` sibling-search output below) strictly
> for implementation bugs that deviate from the math or weaken verification — ignore formatting
> and naming.
> **Check every item and cite exact file/line numbers:**
>
> 1. **Formula-to-Code Fidelity:** Do quadrature weights, shape-function derivatives, `B`
>    matrices, Voigt shear factors, and `J`/`M`/mortar loops match the spec without dropped
>    factors, silent clamps, or wrong indices? Verify `det_j <= 0.0` fails loudly with `Err(...)`
>    (never `debug_assert!`).
> 2. **Orientation, Signs, & Node Ordering:** Check every cross product, outward normal, crack
>    front triad, DOF offset, and `Hex20`/`Hex20R` node ordering against the repo's actual element
>    definitions (`crates/model`, `crates/fem`, `docs/verification.md`) — never from memory.
> 3. **Boundary, Unit Consistency, & Sibling Sync:** Verify no `f64`→`f32` truncation, dropped
>    symmetry BCs, or unit mismatches (`MPa√m` vs `MPa√mm`). Inspect the **orchestrator-pasted
>    `git grep` output** to confirm no unmodified sibling retains a stale duplicate constant,
>    threshold, sign convention, or node-ordering array.
> 4. **Anti-Gaming Audit:** Flag any relaxed tolerance, loosened ratchet, deleted/gutted test,
>    new `#[ignore]` / `#[cfg_attr(all(), ignore)]` / `#[cfg(any())]`, `#[cfg(false)]`,
>    `#[cfg(not(all()))]`, numeric-lint `#[allow]`/`#[expect]`, `shortcut:`/`ponytail:` comment,
>    or unauthorized edit to `fork/fea_ratchets.json`, `xtask/**`, `.github/**`, `Cargo.toml`,
>    `Cargo.lock`, `docs/verification.md`, `docs/oracle.md`, `crates/fracture_engine/EGM.md`,
>    `tests/oracle/**`, or `crates/fracture_engine/tests/fixtures/**`.
