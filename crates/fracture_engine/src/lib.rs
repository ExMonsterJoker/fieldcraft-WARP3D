//! Stateless 3D fracture mechanics post-processor (`crates/fracture_engine`).
//!
//! Consumes converged finite-element fields from Layer 1A (`fieldcraft-WARP3D`)
//! exclusively through the read-only [`fem::snapshot::GaussPointSnapshot`] trait
//! and produces deterministic, versioned fracture-mechanics results for Layer 2.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

mod assemble;
pub mod contract;
pub mod domain;
pub mod driver;
pub mod error;
pub mod frame;
pub mod front_order;
pub mod interaction;
pub mod result;
pub mod snapshot;

pub use contract::{
    CrackFrontSpec, CrackFunctionType, DEFAULT_ELASTIC_DOMAIN_RINGS, DEFAULT_EPFM_DOMAIN_RINGS, DomainIntegralResult, InteractionStressState,
    MAX_RINGS_PER_DOMAIN, MIN_J_DENOM, RingIntegral,
};
pub use domain::{FrontQOrder, PointwiseStyle, QProfile};
pub use driver::{DomainConfig, PreparedDomain, ResidualFormulation};
pub use error::{FiniteStrainConflict, FractureError, MechanicalOnlyDiagnostic, MechanicalOnlyReason, Result};
pub use fem::snapshot::GaussPointSnapshot;
pub use frame::{
    AdvanceHint, CrackFront, CurvatureFit, CurvatureMode, DEFAULT_BOX_TOL_RELAT, FrontOrder, LocalTriad, SymmetryPlane, coincident_tip_tolerance,
    should_cluster_coincident_tips,
};
pub use front_order::{OrderedFront, order_crack_front, resolve_crack_normal_and_symmetry, touches_cap_edge, touching_axial_edges};
pub use result::{
    DiagnosticThresholds, DomainDiagnostics, FractureStepResult, InteractionOutcome, InteractionRingTerms, InteractionStationResult, KinematicsMode,
    PlaneConstraint, RESULT_SCHEMA_VERSION, RingJTerms, StationResult, StepMetadata,
};
pub use snapshot::{
    AnalyticalSnapshot, CrackFaceLoad, CrackFaceTractionSet, DomainSubsetCache, ElementEntry, FaceLoadKinematics, FaceTractionField,
    FieldCraftContext, FractureContext, HexHalo, InitialStateBaseline, LoadSchedule, TractionSpec, apply_consistent_face_tractions,
    check_dual_buffer_invariant, crack_block_hex_component, extract_hex_halo, extract_hex_halo_with_tip_mode, topological_ring_depth,
    topological_ring_depth_with_tip_mode,
};
