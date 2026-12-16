//! Topological ring expansion, `q`-fields, halo extrapolation, and domain `J`-integrals (Stage 1 & 3).

pub mod extrap;
pub mod face_j;
pub mod j_integral;
pub mod q_field;
pub mod rings;

pub use extrap::{
    eval_element_scalar_dx1, eval_element_voigt6_dx1, extrapolate_effective_initial_eigenstrain_halo, extrapolate_scalar_halo,
    extrapolate_small_strain_halo, extrapolate_voigt6_halo, hex8_extrap_matrix, hex20_ls_extrap_matrix, isotropic_elastic_strain_voigt6,
};
#[allow(deprecated)]
pub use face_j::{evaluate_j_face_bar, evaluate_small_strain_j_face_bar, face_to_hex_xi};
pub use j_integral::{
    J7J8Inputs, SmallStrainVolumeJBar, evaluate_finite_strain_j_mech_bar, evaluate_small_strain_j_mech_bar, evaluate_small_strain_j_volume_bar,
};
pub use q_field::{FrontQOrder, PointwiseStyle, QProfile, element_q_values, front_nodal_q_values};
pub use rings::{RingPlan, StationKind, expand_pointwise_rings, expand_uniform_rings};
