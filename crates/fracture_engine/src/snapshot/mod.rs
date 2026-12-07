//! Snapshot boundary, concrete `FractureContext`, `DomainSubsetCache`,
//! `FieldCraftContext` adapter, `InitialStateBaseline`, and `AnalyticalSnapshot`.

pub mod analytical;
pub mod baseline;
pub mod context;
pub mod fieldcraft;

pub use analytical::AnalyticalSnapshot;
pub use baseline::InitialStateBaseline;
pub use context::{
    CrackFaceLoad, DomainSubsetCache, ElementEntry, FaceTractionField, FractureContext,
    LoadSchedule, TractionSpec,
};
pub use fieldcraft::{
    CrackFaceTractionSet, FieldCraftContext, apply_consistent_face_tractions,
};
pub(crate) use fieldcraft::quad_face_shape;
