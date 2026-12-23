//! Curvature-safe native `Hex20` crack-tube mesher for stationary single-front cracks.
//!
//! Generates conforming, deterministic, `wasm32`-clean 20-node hexahedral meshes for four
//! parametric templates:
//! - [`CrackTemplate::PlateSurface`]: semi-elliptical surface crack in a flat plate (quarter symmetry)
//! - [`CrackTemplate::PlateThrough`]: through-thickness straight-front crack in a flat plate (quarter symmetry)
//! - [`CrackTemplate::PipeAxial`]: axial semi-elliptical ID or OD crack in a cylindrical pipe (quarter symmetry)
//! - [`CrackTemplate::PipeCircumferential`]: circumferential semi-elliptical ID or OD crack in a cylindrical pipe (half symmetry)
//!
//! Ring 1 around the crack front uses 20-distinct-node collapsed `Hex20` wedges (WARP3D Fig. 4.8c
//! untied blunting topology in [`fieldcraft_model::Model`]; when [`TipConnectivity::Tied`] is
//! selected, the canonical `crack_tip_tied` node set is emitted for WARP3D Fig. 4.8b export
//! collapse).

pub mod biarc;
pub mod block;
pub mod curves;
pub mod envelope;
pub mod sweep;
mod templates;
mod tube;

pub use biarc::{CompiledCavityCurve, compile_crack_cavity_curve, compile_crack_cavity_curve_with_prefix};
pub use block::{
    CavityBoxSpec, CrackBlockDiagnostics, CrackBlockMesh, CrackBlockParams, MAX_CORE_TO_BOX_RATIO, MAX_PROJECTION_BACKOFF_STEPS,
    MIN_CORE_TO_BOX_RATIO, MIN_TRANSITION_RINGS, compute_ring_radii, estimate_crack_block_elements, generate_crack_block,
};
pub use curves::{
    AnalyticSurface, CrackFrontCurve, EllipticFrontCurve, ThroughWallFrontCurve, embedded_elliptical, quarter_elliptical_corner,
    semi_elliptical_surface, through_wall,
};
pub use envelope::{
    BoreSurfaceSpec, DualBufferStatus, EnvelopeSpec, MAX_BORE_FACES, MIN_DUAL_BUFFER_RATIO, MIN_DUAL_BUFFER_RINGS, check_dual_buffer,
    classify_opposite_wall_breakthrough, project_onto_cavity_and_creases, refine_intersection_crease,
};
pub use fieldcraft_model::TipMode;
pub use sweep::{MAX_KAPPA_R, MAX_TWIST_DEG, MAX_TWIST_SUBDIVISIONS, SweepFrame, SweepResult, build_sweep_frames};
pub use tube::full_box_sector_split;

use std::collections::BTreeMap;
use std::f64::consts::PI;

use fieldcraft_model::{ElementKind, MAX_COORD};

use crate::quality::{GateOptions, validity_gate_elements};
use crate::{Error, Result};

/// Maximum generated elements on native targets before allocation.
pub const MAX_CRACK_ELEMENTS_NATIVE: usize = 500_000;

/// Maximum generated elements on `wasm32` targets before allocation.
pub const MAX_CRACK_ELEMENTS_WASM: usize = 50_000;

/// Target-specific element count cap.
pub fn max_crack_elements() -> usize {
    #[cfg(target_arch = "wasm32")]
    {
        MAX_CRACK_ELEMENTS_WASM
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        MAX_CRACK_ELEMENTS_NATIVE
    }
}

/// Parametric crack geometry template.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CrackTemplate {
    PlateSurface,
    PlateThrough,
    PipeAxial,
    PipeCircumferential,
}

/// Pipe wall side containing the surface crack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum WallSide {
    #[default]
    Id,
    Od,
}

/// Crack-tip Ring-1 node connectivity mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TipConnectivity {
    /// Distinct coincident tip nodes per angular sector (WARP3D Fig. 4.8c blunting).
    #[default]
    Untied,
    /// Emits `crack_tip_tied` node set for WARP3D Fig. 4.8b tied-tip export collapse.
    Tied,
}

/// Midside node placement on Ring-1 radial edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum MidsidePosition {
    /// Standard midpoint (`0.5`).
    #[default]
    Midpoint,
    /// Quarter-point (`0.25`) for linear-elastic `1/sqrt(r)` singularity.
    QuarterPoint,
}

impl MidsidePosition {
    /// Fractional position along Ring-1 radial edges from the tip.
    pub fn fraction(self) -> f64 {
        match self {
            MidsidePosition::Midpoint => 0.5,
            MidsidePosition::QuarterPoint => 0.25,
        }
    }
}

/// Input parameters for [`generate_crack_mesh`] (all lengths in SI metres).
#[derive(Debug, Clone, PartialEq)]
pub struct CrackParams {
    pub template: CrackTemplate,
    pub wall_side: WallSide,
    /// Crack depth (surface/pipe) or half-length (through-wall), in metres.
    pub a: f64,
    /// Semi-elliptical half-length along the surface (unused for `PlateThrough`), in metres.
    pub c: Option<f64>,
    /// Plate or pipe wall thickness, in metres.
    pub t: f64,
    /// Plate half-width (plates only), in metres.
    pub width: Option<f64>,
    /// Plate half-height (plates only), in metres.
    pub height: Option<f64>,
    /// Pipe inner radius (pipes only), in metres.
    pub r_i: Option<f64>,
    /// Pipe half-length (axial) or full half-length (circumferential), in metres.
    pub length: Option<f64>,
    pub tip_connectivity: TipConnectivity,
    pub midside_position: MidsidePosition,
    /// Target `R_box / a` ratio before curvature/ligament clamping (`0.01..=0.25`).
    pub tube_radius_ratio: f64,
    /// Concentric polar rings inside `0.792 * R_box` (`3..=12`).
    pub n_rings: usize,
    /// Geometric progression ratio between adjacent polar rings (`1.0..=3.0`).
    pub ring_grading: f64,
    /// Angular sectors over `180°` (even integer `4..=16`).
    pub n_sectors: usize,
    /// Elements along the crack front (even integer `8..=40`).
    pub n_phi: usize,
    /// Free-surface front clustering exponent (`1.0..=3.0`).
    pub phi_clustering: f64,
    /// Whether `mesh.crack` should apply default symmetry BCs.
    pub apply_symmetry_bcs: bool,
}

impl Default for CrackParams {
    fn default() -> Self {
        Self {
            template: CrackTemplate::PlateSurface,
            wall_side: WallSide::Id,
            a: 0.01,
            c: Some(0.025),
            t: 0.025,
            width: Some(0.1),
            height: Some(0.1),
            r_i: None,
            length: None,
            tip_connectivity: TipConnectivity::Untied,
            midside_position: MidsidePosition::Midpoint,
            tube_radius_ratio: 0.05,
            n_rings: 6,
            ring_grading: 1.8,
            n_sectors: 8,
            n_phi: 20,
            phi_clustering: 1.75,
            apply_symmetry_bcs: true,
        }
    }
}

/// Canonical node, element, and face sets emitted by [`generate_crack_mesh`].
///
/// Indices are 0-based into [`CrackMesh::points`] and [`CrackMesh::elements`]; face numbers
/// are 1-based (`1..=6`) matching [`ElementKind::Hex20::faces`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CrackSets {
    pub node_sets: BTreeMap<String, Vec<u32>>,
    pub element_sets: BTreeMap<String, Vec<u32>>,
    pub face_sets: BTreeMap<String, Vec<(u32, u8)>>,
}

/// Dimensionless ratios and sizing summary computed during parameter validation.
#[derive(Debug, Clone, PartialEq)]
pub struct CrackSummary {
    pub a_over_t: f64,
    pub a_over_c: Option<f64>,
    pub ri_over_t: Option<f64>,
    pub r_box: f64,
    pub r_box_over_a: f64,
    pub curvature_clamped: bool,
    pub estimated_elements: usize,
}

/// Generated `Hex20` crack-tube mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct CrackMesh {
    pub points: Vec<[f64; 3]>,
    pub elements: Vec<[u32; 20]>,
    pub sets: CrackSets,
    pub summary: CrackSummary,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedLayout {
    pub a: f64,
    pub c: f64,
    pub t: f64,
    pub width: f64,
    pub height: f64,
    pub r_i: f64,
    pub length: f64,
    pub r_box: f64,
    pub xi_out: f64,
    pub u_box: f64,
    pub n_rad: usize,
    pub n_trans: usize,
    pub n_blend: usize,
    pub n_lig: usize,
    pub n_far: usize,
    pub n_top: usize,
}

/// Generated uniform-refinement `Hex20` crack-tube mesh with exact physical ring radii.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformCrackMesh {
    pub mesh: CrackMesh,
    /// Outer physical radius (SI metres) of each polar ring `1..=n_rings` inside `0.792 * R_box`.
    pub ring_outer_radii: Vec<f64>,
    /// Integer refinement multiplier `k >= 2` (e.g., `2`, `3`, `4`).
    pub refinement_level: usize,
}

fn require_pos(name: &str, v: f64) -> Result<f64> {
    if !v.is_finite() || v <= 0.0 || v > MAX_COORD {
        return Err(Error::Invalid(format!("{name} must be finite, positive, and <= {MAX_COORD}, got {v}")));
    }
    Ok(v)
}

fn require_opt_pos(name: &str, v: Option<f64>) -> Result<f64> {
    let val = v.ok_or_else(|| Error::Invalid(format!("{name} is required for this crack template")))?;
    require_pos(name, val)
}

/// Validates [`CrackParams`] and computes curvature-safe `R_box` and estimated element count
/// before allocating any mesh buffers.
pub fn validate_params(params: &CrackParams) -> Result<CrackSummary> {
    validate_internal(params).map(|(summary, _)| summary)
}

pub(crate) fn validate_internal(params: &CrackParams) -> Result<(CrackSummary, ValidatedLayout)> {
    let a = require_pos("a", params.a)?;
    let t = require_pos("t", params.t)?;

    if !params.tube_radius_ratio.is_finite() || !(0.01..=0.25).contains(&params.tube_radius_ratio) {
        return Err(Error::Invalid(format!("tube_radius_ratio must be in 0.01..=0.25, got {}", params.tube_radius_ratio)));
    }
    if !(3..=12).contains(&params.n_rings) {
        return Err(Error::Invalid(format!("n_rings must be in 3..=12, got {}", params.n_rings)));
    }
    if !params.ring_grading.is_finite() || !(1.0..=3.0).contains(&params.ring_grading) {
        return Err(Error::Invalid(format!("ring_grading must be in 1.0..=3.0, got {}", params.ring_grading)));
    }
    if !(4..=16).contains(&params.n_sectors) || !params.n_sectors.is_multiple_of(2) {
        return Err(Error::Invalid(format!("n_sectors must be an even integer in 4..=16, got {}", params.n_sectors)));
    }
    if !(8..=40).contains(&params.n_phi) || !params.n_phi.is_multiple_of(2) {
        return Err(Error::Invalid(format!("n_phi must be an even integer in 8..=40, got {}", params.n_phi)));
    }
    if !params.phi_clustering.is_finite() || !(1.0..=3.0).contains(&params.phi_clustering) {
        return Err(Error::Invalid(format!("phi_clustering must be in 1.0..=3.0, got {}", params.phi_clustering)));
    }

    let target_r_box = params.tube_radius_ratio * a;
    let mut a_over_c = None;
    let mut ri_over_t = None;
    let curvature_clamped;

    let (c, width, height, r_i, length, r_box, xi_out, u_box) = match params.template {
        CrackTemplate::PlateSurface => {
            let c = require_opt_pos("c", params.c)?;
            let width = require_opt_pos("width", params.width)?;
            let height = require_opt_pos("height", params.height)?;
            if a >= 0.85 * t {
                return Err(Error::Invalid(format!("a ({a}) must be < 0.85 * t ({})", 0.85 * t)));
            }
            let rho_min = (a * a / c).min(c * c / a);
            let curv_cap = 0.768 * rho_min;
            let lig_cap = 0.45 * (t - a);
            let r_box = target_r_box.min(curv_cap).min(lig_cap);
            curvature_clamped = r_box < target_r_box - 1e-15 * a;
            if (t - a) <= 2.0 * r_box {
                return Err(Error::Invalid(format!("remaining ligament (t - a = {}) must exceed 2 * R_box ({})", t - a, 2.0 * r_box)));
            }
            let xi_out = (0.48 * a).min(0.70 * (t - a)).max(1.25 * r_box);
            if xi_out >= t - a {
                return Err(Error::Invalid("insufficient depth ligament for outer tube transition".into()));
            }
            let u_box = (c + xi_out + 0.5 * (t - a)).min(0.95 * width);
            if u_box <= c + xi_out || u_box >= width {
                return Err(Error::Invalid(format!("plate width ({width}) is too small for crack length c ({c}) + transition")));
            }
            if r_box >= 0.5 * height {
                return Err(Error::Invalid(format!("plate height ({height}) is too small for tube radius R_box ({r_box})")));
            }
            a_over_c = Some(a / c);
            (c, width, height, 0.0, 0.0, r_box, xi_out, u_box)
        }
        CrackTemplate::PlateThrough => {
            let width = require_opt_pos("width", params.width)?;
            let height = require_opt_pos("height", params.height)?;
            if a >= 0.85 * width {
                return Err(Error::Invalid(format!("a ({a}) must be < 0.85 * width ({})", 0.85 * width)));
            }
            let lig_cap = 0.45 * (width - a);
            let r_box = target_r_box.min(lig_cap);
            curvature_clamped = r_box < target_r_box - 1e-15 * a;
            if (width - a) <= 2.0 * r_box {
                return Err(Error::Invalid(format!("remaining ligament (width - a = {}) must exceed 2 * R_box ({})", width - a, 2.0 * r_box)));
            }
            if a <= 2.0 * r_box {
                return Err(Error::Invalid(format!("crack half-length a ({a}) must exceed 2 * R_box ({})", 2.0 * r_box)));
            }
            if r_box >= 0.5 * height {
                return Err(Error::Invalid(format!("plate height ({height}) is too small for tube radius R_box ({r_box})")));
            }
            (0.0, width, height, 0.0, 0.0, r_box, 0.0, a + r_box)
        }
        CrackTemplate::PipeAxial => {
            let c = require_opt_pos("c", params.c)?;
            let r_i = require_opt_pos("r_i", params.r_i)?;
            let length = require_opt_pos("length", params.length)?;
            if a >= 0.85 * t {
                return Err(Error::Invalid(format!("a ({a}) must be < 0.85 * t ({})", 0.85 * t)));
            }
            if r_i + t > MAX_COORD {
                return Err(Error::Invalid("pipe outer radius exceeds MAX_COORD".into()));
            }
            let rho_min = (a * a / c).min(c * c / a);
            let curv_cap = 0.768 * rho_min;
            let lig_cap = 0.45 * (t - a);
            let r_box = target_r_box.min(curv_cap).min(lig_cap);
            curvature_clamped = r_box < target_r_box - 1e-15 * a;
            if (t - a) <= 2.0 * r_box {
                return Err(Error::Invalid(format!("remaining ligament (t - a = {}) must exceed 2 * R_box ({})", t - a, 2.0 * r_box)));
            }
            let xi_out = (0.48 * a).min(0.70 * (t - a)).max(1.25 * r_box);
            if xi_out >= t - a {
                return Err(Error::Invalid("insufficient wall ligament for outer tube transition".into()));
            }
            let u_box = (c + xi_out + 0.5 * (t - a)).min(0.95 * length);
            if u_box <= c + xi_out || u_box >= length {
                return Err(Error::Invalid(format!("pipe length ({length}) is too small for crack half-length c ({c}) + transition")));
            }
            if r_box >= 0.5 * PI * r_i {
                return Err(Error::Invalid(format!("pipe inner circumference is too small for tube radius R_box ({r_box})")));
            }
            a_over_c = Some(a / c);
            ri_over_t = Some(r_i / t);
            (c, 0.0, 0.0, r_i, length, r_box, xi_out, u_box)
        }
        CrackTemplate::PipeCircumferential => {
            let c = require_opt_pos("c", params.c)?;
            let r_i = require_opt_pos("r_i", params.r_i)?;
            let length = require_opt_pos("length", params.length)?;
            if a >= 0.85 * t {
                return Err(Error::Invalid(format!("a ({a}) must be < 0.85 * t ({})", 0.85 * t)));
            }
            let r_o = r_i + t;
            if r_o > MAX_COORD {
                return Err(Error::Invalid("pipe outer radius exceeds MAX_COORD".into()));
            }
            let r_mouth = match params.wall_side {
                WallSide::Id => r_i,
                WallSide::Od => r_o,
            };
            let psi_c = c / r_mouth;
            if psi_c >= 0.85 * PI {
                return Err(Error::Invalid(format!("circumferential crack half-angle ({psi_c} rad) must be < 0.85 * PI")));
            }
            let rho_min = tube::circumferential_min_curvature(r_i, t, a, psi_c, params.wall_side);
            let curv_cap = 0.768 * rho_min;
            let lig_cap = 0.45 * (t - a);
            let r_box = target_r_box.min(curv_cap).min(lig_cap);
            curvature_clamped = r_box < target_r_box - 1e-15 * a;
            if (t - a) <= 2.0 * r_box {
                return Err(Error::Invalid(format!("remaining ligament (t - a = {}) must exceed 2 * R_box ({})", t - a, 2.0 * r_box)));
            }
            let xi_out = (0.48 * a).min(0.70 * (t - a)).max(1.25 * r_box);
            if xi_out >= t - a {
                return Err(Error::Invalid("insufficient wall ligament for outer tube transition".into()));
            }
            let psi_out = psi_c + xi_out / r_mouth;
            let psi_box = (psi_out + 0.5 * (t - a) / r_mouth).min(0.92 * PI);
            if psi_box <= psi_out || psi_box >= PI {
                return Err(Error::Invalid("pipe circumference is too small for crack half-length c + transition".into()));
            }
            if r_box >= 0.5 * length {
                return Err(Error::Invalid(format!("pipe length ({length}) is too small for tube radius R_box ({r_box})")));
            }
            a_over_c = Some(a / c);
            ri_over_t = Some(r_i / t);
            (c, 0.0, 0.0, r_i, length, r_box, xi_out, psi_box)
        }
    };

    let n_blend = 4usize;
    let n_lig = 4usize;
    // INVARIANT (Pressurized Pipe Circumferential Mesh & Crack-Tube Transition):
    // Keep circumferential element spans <= 10-15 deg around the 180-deg half-pipe
    // (16-24 elements) and include graded circumferential transition layers
    // outside the crack tube (growth ratio <= 2-3x).
    let n_far = match params.template {
        CrackTemplate::PipeCircumferential => 18usize,
        _ => 6usize,
    };
    let n_top = match params.template {
        CrackTemplate::PipeAxial => 24usize,
        _ => 6usize,
    };
    let n_rad = 2usize;
    let n_trans = 1usize;

    let (n_v, n_h) = tube::sector_split(params.n_sectors);
    let k_split = params.n_phi / 2;
    let estimated_elements = match params.template {
        CrackTemplate::PlateThrough => {
            let tube_2d = (params.n_rings + 1) * params.n_sectors;
            let left_2d = n_v * n_lig;
            let right_2d = n_v * n_far;
            let top_2d = (n_lig + n_h + n_far) * n_top;
            (tube_2d + left_2d + right_2d + top_2d) * params.n_phi
        }
        _ => {
            let tube = (params.n_rings + 1) * params.n_sectors * params.n_phi;
            let interior_2d = k_split * k_split + 2 * n_rad * k_split;
            let base_2d = interior_2d + n_blend * params.n_phi + 2 * n_lig * k_split + n_far * k_split;
            let top_2d = base_2d + n_h * params.n_phi;
            tube + base_2d * n_v + top_2d * n_top
        }
    };

    let limit = max_crack_elements();
    if estimated_elements > limit {
        return Err(Error::Limit(format!("estimated crack mesh element count ({estimated_elements}) exceeds target limit ({limit})")));
    }

    let summary = CrackSummary { a_over_t: a / t, a_over_c, ri_over_t, r_box, r_box_over_a: r_box / a, curvature_clamped, estimated_elements };
    let layout = ValidatedLayout { a, c, t, width, height, r_i, length, r_box, xi_out, u_box, n_rad, n_trans, n_blend, n_lig, n_far, n_top };
    Ok((summary, layout))
}

fn finalize_crack_mesh(mut mesh: CrackMesh) -> Result<CrackMesh> {
    // Normalize set ordering deterministically.
    for nodes in mesh.sets.node_sets.values_mut() {
        nodes.sort_unstable();
        nodes.dedup();
    }
    for elems in mesh.sets.element_sets.values_mut() {
        elems.sort_unstable();
        elems.dedup();
    }
    for faces in mesh.sets.face_sets.values_mut() {
        faces.sort_unstable();
        faces.dedup();
    }

    // Run the centralized validity gate on every generated Hex20 element.
    let gate = validity_gate_elements(
        mesh.elements.iter().enumerate().map(|(i, conn)| {
            let xyz: Vec<[f64; 3]> = conn.iter().map(|&nid| mesh.points[nid as usize]).collect();
            ((i + 1) as u32, ElementKind::Hex20, xyz)
        }),
        &GateOptions::default(),
    )?;
    gate.into_result()?;

    Ok(mesh)
}

/// Generates a validated, positively oriented `Hex20` crack-tube mesh for `params`.
pub fn generate_crack_mesh(params: &CrackParams) -> Result<CrackMesh> {
    let (summary, layout) = validate_internal(params)?;
    let mesh = match params.template {
        CrackTemplate::PlateSurface => templates::build_plate_surface(params, layout, summary)?,
        CrackTemplate::PlateThrough => templates::build_plate_through(params, layout, summary)?,
        CrackTemplate::PipeAxial => templates::build_pipe_axial(params, layout, summary)?,
        CrackTemplate::PipeCircumferential => templates::build_pipe_circumferential(params, layout, summary)?,
    };
    finalize_crack_mesh(mesh)
}

/// Generates a uniformly refined `PlateSurface` `Hex20` mesh (`134 * level^3` elements) over
/// fixed smooth coordinate stretching maps for `level >= 2`.
pub fn generate_uniform_crack_mesh(params: &CrackParams, level: usize) -> Result<UniformCrackMesh> {
    if params.template != CrackTemplate::PlateSurface {
        return Err(Error::Invalid(format!("uniform crack mesh refinement only supports PlateSurface, got {:?}", params.template)));
    }
    if level < 2 {
        return Err(Error::Invalid(format!("uniform refinement level must be >= 2, got {level}")));
    }

    let k3 = level
        .checked_mul(level)
        .and_then(|v| v.checked_mul(level))
        .ok_or_else(|| Error::Limit("uniform crack mesh element count overflow".into()))?;
    let estimated_elements = 134usize.checked_mul(k3).ok_or_else(|| Error::Limit("uniform crack mesh element count overflow".into()))?;
    let limit = max_crack_elements();
    if estimated_elements > limit {
        return Err(Error::Limit(format!("estimated uniform crack mesh element count ({estimated_elements}) exceeds target limit ({limit})")));
    }

    // Validate geometric parameters using the shared validator on a valid base count tuple.
    let base_params = CrackParams { n_rings: 6, n_sectors: 8, n_phi: 8, ..params.clone() };
    let (mut summary, mut layout) = validate_internal(&base_params)?;
    summary.estimated_elements = estimated_elements;
    layout.n_rad = level;
    layout.n_trans = level;
    layout.n_blend = level;
    layout.n_lig = level;
    layout.n_far = level;
    layout.n_top = 2 * level;

    let (mesh, ring_outer_radii) = templates::build_plate_surface_uniform(params, layout, summary, level)?;
    let mesh = finalize_crack_mesh(mesh)?;
    Ok(UniformCrackMesh { mesh, ring_outer_radii, refinement_level: level })
}

#[cfg(test)]
mod tests;
