//! Crack-front topology, orthonormal triads, curvature, and front-area integration (Stage 1).

pub mod curvature;
pub mod front;
pub mod front_area;
pub mod triad;

pub use curvature::{CurvatureFit, CurvatureMode, compute_e33, fit_station_curvature};
pub use front::{CrackFront, DEFAULT_BOX_TOL_RELAT, FrontOrder, SymmetryPlane, coincident_tip_tolerance, should_cluster_coincident_tips};
pub use front_area::compute_front_q_area;
pub use triad::{AdvanceHint, LocalTriad, compute_station_tangent};
