//! ASME V&V 10.1-2012 Verification and Validation suite for `fieldcraft-WARP3D` (`warp3d/develop`).
//!
//! - Offline CI gate (`cargo test -p fieldcraft-warp3d --test vv10`): Tier 0 pure-Rust math,
//!   Approach 1 utilities, and uniform 3D crack-mesh preflight invariants (`< 5 s`, no WARP3D).
//! - Live WARP3D 18.5.0 gate (`FIELDCRAFT_REQUIRE_WARP3D=1 cargo test -p fieldcraft-warp3d --test vv10 -- --ignored --nocapture`):
//!   Tier 1 Sneddon analytical code verification, Tier 2 `PlateSurface` spatial + load-step
//!   calculation verification, and Tier 4 physical validation (`NASA/TM-2012-217456` Appendix A
//!   Approach 1 pre-tearing CMOD), serialized under a process-global mutex.

#[path = "../common/mod.rs"]
mod common;
mod gci;
mod harness;
mod stats;
mod tier0_offline;
mod tier1_sneddon;
mod tier2_plate_surface;
mod tier4_validation;

pub(crate) const MAX_WORKSTATION_RSS_KIB: u64 = 5 * 1024 * 1024;
