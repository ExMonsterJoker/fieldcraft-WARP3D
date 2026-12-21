//! Snapshot boundary, concrete `FractureContext`, `DomainSubsetCache`,
//! `FieldCraftContext` adapter, `InitialStateBaseline`, and `AnalyticalSnapshot`.

pub mod analytical;
pub mod baseline;
pub mod context;
pub mod fieldcraft;
pub mod halo;

pub use analytical::AnalyticalSnapshot;
pub use baseline::InitialStateBaseline;
pub use context::{
    CrackFaceLoad, DomainSubsetCache, ElementEntry, FaceLoadKinematics, FaceTractionField, FractureContext, LoadSchedule, TractionSpec,
};
pub(crate) use fieldcraft::quad_face_shape;
pub use fieldcraft::{CrackFaceTractionSet, FieldCraftContext, apply_consistent_face_tractions};
pub use halo::{
    HexHalo, check_dual_buffer_invariant, crack_block_hex_component, extract_hex_halo, extract_hex_halo_with_tip_mode, topological_ring_depth,
    topological_ring_depth_with_tip_mode,
};
