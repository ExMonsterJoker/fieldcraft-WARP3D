//! Metadata records for curve-swept crack blocks (`mesh.crack_block`).
//!
//! Each generated crack block keeps 20 distinct node IDs per Ring-1 `Hex20` wedge in [`Model`]
//! and stores only lightweight metadata here (`FORMAT_VERSION = 7` compatible via
//! `#[serde(default, skip_serializing_if = "Vec::is_empty")]`).

use serde::{Deserialize, Serialize};

use crate::{Error, MAX_COORD, MAX_DEFINITIONS, Model, Result, check_name, context};

/// Maximum input vertices for `CrackCurveInput::Points` (distinct from
/// `fluid_zones::MAX_CURVE_POINTS = 1000`).
pub const MAX_CRACK_CURVE_POINTS: usize = 512;

/// Maximum compiled `BiarcSeg2` segments per cavity, bounding adaptive subdivision and cutter
/// face count.
pub const MAX_BIARC_SEGMENTS: usize = 128;

/// Tolerance for unit-length and orthogonality checks on crack-plane basis and wall normals.
const BASIS_UNIT_TOL: f64 = 1e-6; // unit-factors: dimensionless unit-vector norm tolerance

fn check_finite_coord_3(what: &str, p: [f64; 3]) -> Result<()> {
    if !p.iter().all(|c| c.is_finite() && c.abs() <= MAX_COORD) {
        return Err(Error::Invalid(format!("{what} must have finite coordinates within ±{MAX_COORD}, got {p:?}")));
    }
    Ok(())
}

fn check_finite_coord_2(what: &str, p: [f64; 2]) -> Result<()> {
    if !p.iter().all(|c| c.is_finite() && c.abs() <= MAX_COORD) {
        return Err(Error::Invalid(format!("{what} must have finite coordinates within ±{MAX_COORD}, got {p:?}")));
    }
    Ok(())
}

fn check_pos_len(what: &str, v: f64) -> Result<()> {
    if !v.is_finite() || v <= 0.0 || v > MAX_COORD {
        return Err(Error::Invalid(format!("{what} must be finite, positive, and <= {MAX_COORD}, got {v}")));
    }
    Ok(())
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn check_unit_vec3(what: &str, v: [f64; 3]) -> Result<()> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(Error::Invalid(format!("{what} must be finite, got {v:?}")));
    }
    let norm = dot3(v, v).sqrt();
    if !norm.is_finite() || (norm - 1.0).abs() > BASIS_UNIT_TOL {
        return Err(Error::Invalid(format!("{what} must be unit-length (|norm - 1| <= {BASIS_UNIT_TOL}), got norm={norm}")));
    }
    Ok(())
}

fn check_nonzero_vec3(what: &str, v: [f64; 3]) -> Result<()> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(Error::Invalid(format!("{what} must be finite, got {v:?}")));
    }
    let norm = dot3(v, v).sqrt();
    if !norm.is_finite() || norm == 0.0 {
        return Err(Error::Invalid(format!("{what} must be non-zero, got {v:?}")));
    }
    Ok(())
}

/// Canonical SI input describing a planar crack-front curve for `geometry.crack_cavity`.
///
/// Stored on [`CrackCavityRecord`] as provenance; [`CrackCavityRecord::biarcs`] is the
/// authoritative replay geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CrackCurveInput {
    /// Analytic constructor curve (`quarter_elliptical_corner`, `semi_elliptical_surface`,
    /// `embedded_ellipse`, `straight_through`, etc.).
    Constructor { curve_kind: String, a: f64, c: f64, t: f64, point: [f64; 3], tangent: [f64; 3], crack_normal: [f64; 3] },
    /// User-supplied ordered 3D crack-front points in SI metres.
    Points {
        points: Vec<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start_tangent: Option<[f64; 3]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_tangent: Option<[f64; 3]>,
        #[serde(default)]
        closed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        wake_polygon: Option<Vec<[f64; 2]>>,
    },
}

impl CrackCurveInput {
    pub fn validate(&self) -> Result<()> {
        match self {
            CrackCurveInput::Constructor { curve_kind, a, c, t, point, tangent, crack_normal } => {
                if curve_kind.trim().is_empty() {
                    return Err(Error::Invalid("curve_kind must not be empty".into()));
                }
                check_pos_len("curve.a", *a)?;
                check_pos_len("curve.c", *c)?;
                check_pos_len("curve.t", *t)?;
                check_finite_coord_3("curve.point", *point)?;
                check_nonzero_vec3("curve.tangent", *tangent)?;
                check_nonzero_vec3("curve.crack_normal", *crack_normal)?;
            }
            CrackCurveInput::Points { points, start_tangent, end_tangent, closed, wake_polygon } => {
                let min_pts = if *closed { 3 } else { 2 };
                if points.len() < min_pts {
                    return Err(Error::Invalid(format!(
                        "curve.points requires at least {min_pts} points for {} curve, got {}",
                        if *closed { "a closed" } else { "an open" },
                        points.len()
                    )));
                }
                if points.len() > MAX_CRACK_CURVE_POINTS {
                    return Err(Error::Limit(format!("curve.points holds at most {MAX_CRACK_CURVE_POINTS} points, got {}", points.len())));
                }
                for (i, p) in points.iter().enumerate() {
                    check_finite_coord_3(&format!("curve.points[{i}]"), *p)?;
                }
                if let Some(t) = start_tangent {
                    check_nonzero_vec3("curve.start_tangent", *t)?;
                }
                if let Some(t) = end_tangent {
                    check_nonzero_vec3("curve.end_tangent", *t)?;
                }
                if let Some(poly) = wake_polygon {
                    if poly.len() < 3 {
                        return Err(Error::Invalid(format!("curve.wake_polygon requires at least 3 vertices, got {}", poly.len())));
                    }
                    if poly.len() > MAX_CRACK_CURVE_POINTS {
                        return Err(Error::Limit(format!("curve.wake_polygon holds at most {MAX_CRACK_CURVE_POINTS} vertices, got {}", poly.len())));
                    }
                    for (i, p) in poly.iter().enumerate() {
                        check_finite_coord_2(&format!("curve.wake_polygon[{i}]"), *p)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// One planar `G1` biarc segment in the crack-plane `(u, v)` basis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BiarcSeg2 {
    Line { start: [f64; 2], end: [f64; 2], s0: f64, s1: f64 },
    Arc { start: [f64; 2], end: [f64; 2], center: [f64; 2], radius: f64, sweep_rad: f64, s0: f64, s1: f64 },
}

impl BiarcSeg2 {
    pub fn validate(&self) -> Result<()> {
        match self {
            BiarcSeg2::Line { start, end, s0, s1 } => {
                check_finite_coord_2("biarc.start", *start)?;
                check_finite_coord_2("biarc.end", *end)?;
                if !s0.is_finite() || !s1.is_finite() || *s1 <= *s0 {
                    return Err(Error::Invalid(format!("biarc arc-length span must satisfy finite s1 > s0, got [{s0}, {s1}]")));
                }
            }
            BiarcSeg2::Arc { start, end, center, radius, sweep_rad, s0, s1 } => {
                check_finite_coord_2("biarc.start", *start)?;
                check_finite_coord_2("biarc.end", *end)?;
                check_finite_coord_2("biarc.center", *center)?;
                check_pos_len("biarc.radius", *radius)?;
                if !sweep_rad.is_finite() || *sweep_rad == 0.0 || sweep_rad.abs() > 2.0 * std::f64::consts::PI + BASIS_UNIT_TOL {
                    return Err(Error::Invalid(format!("biarc.sweep_rad must be finite, non-zero, and within ±2π, got {sweep_rad}")));
                }
                if !s0.is_finite() || !s1.is_finite() || *s1 <= *s0 {
                    return Err(Error::Invalid(format!("biarc arc-length span must satisfy finite s1 > s0, got [{s0}, {s1}]")));
                }
            }
        }
        Ok(())
    }

    pub fn s0(&self) -> f64 {
        match self {
            BiarcSeg2::Line { s0, .. } | BiarcSeg2::Arc { s0, .. } => *s0,
        }
    }

    pub fn s1(&self) -> f64 {
        match self {
            BiarcSeg2::Line { s1, .. } | BiarcSeg2::Arc { s1, .. } => *s1,
        }
    }
}

/// Exact analytic geometry of one planar or cylindrical cavity or wake wall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CavityWallGeometry {
    Plane { origin: [f64; 3], normal: [f64; 3] },
    Cylinder { axis_origin: [f64; 3], axis_dir: [f64; 3], radius: f64 },
}

impl CavityWallGeometry {
    pub fn validate(&self) -> Result<()> {
        match self {
            CavityWallGeometry::Plane { origin, normal } => {
                check_finite_coord_3("wall.origin", *origin)?;
                check_unit_vec3("wall.normal", *normal)?;
            }
            CavityWallGeometry::Cylinder { axis_origin, axis_dir, radius } => {
                check_finite_coord_3("wall.axis_origin", *axis_origin)?;
                check_unit_vec3("wall.axis_dir", *axis_dir)?;
                check_pos_len("wall.radius", *radius)?;
            }
        }
        Ok(())
    }
}

/// Pure L0 descriptor pairing a tagged cavity/wake face label with its station span and exact
/// analytic wall geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CavityWallDescriptor {
    pub face_label: String,
    pub s0: f64,
    pub s1: f64,
    pub geometry: CavityWallGeometry,
}

impl CavityWallDescriptor {
    pub fn validate(&self) -> Result<()> {
        if self.face_label.trim().is_empty() {
            return Err(Error::Invalid("wall descriptor face_label must not be empty".into()));
        }
        if !self.s0.is_finite() || !self.s1.is_finite() || self.s1 < self.s0 {
            return Err(Error::Invalid(format!(
                "wall descriptor `{}` span must satisfy finite s1 >= s0, got [{}, {}]",
                self.face_label, self.s0, self.s1
            )));
        }
        self.geometry.validate()
    }
}

/// Deterministic geometric summary verifying that a host mesh matches its cut cavity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CavityFingerprint {
    pub volume_delta: f64,
    pub cavity_face_count: usize,
    pub wake_face_count: usize,
    pub surface_checksum: u64,
}

impl CavityFingerprint {
    pub fn validate(&self) -> Result<()> {
        if !self.volume_delta.is_finite() || self.volume_delta < 0.0 {
            return Err(Error::Invalid(format!("cavity fingerprint volume_delta must be finite and >= 0, got {}", self.volume_delta)));
        }
        Ok(())
    }
}

/// Durable metadata and compiled biarc replay record for one `geometry.crack_cavity` cut.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrackCavityRecord {
    pub prefix: String,
    pub host_body: String,
    pub plane_origin: [f64; 3],
    pub plane_u: [f64; 3],
    pub plane_v: [f64; 3],
    pub plane_normal: [f64; 3],
    pub curve_input: CrackCurveInput,
    pub biarcs: Vec<BiarcSeg2>,
    pub r_box: f64,
    pub eps_slit: f64,
    pub delta_out: f64,
    pub d_buf: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wake_polygon: Vec<[f64; 2]>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub wall_descriptors: Vec<CavityWallDescriptor>,
    pub fingerprint: CavityFingerprint,
}

impl CrackCavityRecord {
    pub fn validate(&self) -> Result<()> {
        check_name("crack cavity", &self.prefix)?;
        if self.host_body.trim().is_empty() {
            return Err(Error::Invalid("host_body must not be empty".into()));
        }
        check_finite_coord_3("plane_origin", self.plane_origin)?;
        check_unit_vec3("plane_u", self.plane_u)?;
        check_unit_vec3("plane_v", self.plane_v)?;
        check_unit_vec3("plane_normal", self.plane_normal)?;
        if dot3(self.plane_u, self.plane_v).abs() > BASIS_UNIT_TOL
            || dot3(self.plane_u, self.plane_normal).abs() > BASIS_UNIT_TOL
            || dot3(self.plane_v, self.plane_normal).abs() > BASIS_UNIT_TOL
        {
            return Err(Error::Invalid("crack plane basis (plane_u, plane_v, plane_normal) must be mutually orthogonal".into()));
        }
        if dot3(cross3(self.plane_u, self.plane_v), self.plane_normal) < 1.0 - BASIS_UNIT_TOL {
            return Err(Error::Invalid("crack plane basis (plane_u, plane_v, plane_normal) must be right-handed".into()));
        }
        self.curve_input.validate()?;
        if self.biarcs.is_empty() {
            return Err(Error::Invalid("biarcs must contain at least 1 segment".into()));
        }
        if self.biarcs.len() > MAX_BIARC_SEGMENTS {
            return Err(Error::Limit(format!("biarcs holds at most {MAX_BIARC_SEGMENTS} segments, got {}", self.biarcs.len())));
        }
        for seg in &self.biarcs {
            seg.validate()?;
        }
        check_pos_len("r_box", self.r_box)?;
        check_pos_len("eps_slit", self.eps_slit)?;
        check_pos_len("delta_out", self.delta_out)?;
        check_pos_len("d_buf", self.d_buf)?;
        if !self.wake_polygon.is_empty() {
            if self.wake_polygon.len() < 3 {
                return Err(Error::Invalid(format!("wake_polygon requires at least 3 vertices when non-empty, got {}", self.wake_polygon.len())));
            }
            if self.wake_polygon.len() > MAX_CRACK_CURVE_POINTS {
                return Err(Error::Limit(format!("wake_polygon holds at most {MAX_CRACK_CURVE_POINTS} vertices, got {}", self.wake_polygon.len())));
            }
            for (i, p) in self.wake_polygon.iter().enumerate() {
                check_finite_coord_2(&format!("wake_polygon[{i}]"), *p)?;
            }
        }
        for desc in &self.wall_descriptors {
            desc.validate()?;
        }
        self.fingerprint.validate()?;
        Ok(())
    }
}

/// Crack-tip ring-1 topology and singularity mode for curve-swept `Hex20`/`Hex20R` blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TipMode {
    /// Collapsed wedge with 20 distinct node IDs per element, radial mid-sides at `L/4`, straight
    /// Ring-1 outer circumferential chords (`delta = 0`), and solver-level `<prefix>_tip_tied`
    /// DOF equality reduction (Barsoum 1977; Manu 1983; Dhondt 1993).
    #[default]
    CollapsedQuarterPoint,
    /// Collapsed wedge with 20 distinct untied coincident node IDs per element and radial
    /// mid-sides at `L/2` for small-strain EPFM blunting (`Hex20R`).
    CollapsedBluntingMidpoint,
    /// Uncollapsed tubular notch with positive root radius `rho_0` (metres, SI).
    KeyholeRootRadius(f64),
}

impl TipMode {
    /// Validates parameters carried by the tip mode.
    pub fn validate(self) -> Result<()> {
        if let TipMode::KeyholeRootRadius(rho_0) = self
            && (!rho_0.is_finite() || rho_0 <= 0.0 || rho_0 > MAX_COORD)
        {
            return Err(Error::Invalid(format!("keyhole root radius rho_0 must be finite, positive, and <= {MAX_COORD}, got {rho_0}")));
        }
        Ok(())
    }

    /// Whether Ring-1 uses collapsed wedge elements.
    pub fn is_collapsed(self) -> bool {
        !matches!(self, TipMode::KeyholeRootRadius(_))
    }

    /// Whether Ring-1 is an uncollapsed keyhole notch with `rho_0 > 0`.
    pub fn is_keyhole(self) -> bool {
        matches!(self, TipMode::KeyholeRootRadius(_))
    }

    /// Keyhole root radius in SI metres, if [`TipMode::KeyholeRootRadius`].
    pub fn keyhole_radius(self) -> Option<f64> {
        match self {
            TipMode::KeyholeRootRadius(rho_0) => Some(rho_0),
            _ => None,
        }
    }

    /// Whether this mode emits `<prefix>_tip_tied` for solver-level equality reduction.
    pub fn emits_tip_tied(self) -> bool {
        matches!(self, TipMode::CollapsedQuarterPoint)
    }

    /// Fractional position along Ring-1 radial edges from the tip (`0.25` for quarter-point).
    pub fn radial_midside_fraction(self) -> f64 {
        match self {
            TipMode::CollapsedQuarterPoint => 0.25,
            TipMode::CollapsedBluntingMidpoint | TipMode::KeyholeRootRadius(_) => 0.5,
        }
    }
}

/// Fingerprint of a load cloned onto exposed crack-block faces, used by `replace: true` to warn
/// when a user has edited the cloned load since generation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClonedLoadRef {
    pub name: String,
    pub fingerprint: String,
}

impl ClonedLoadRef {
    pub fn validate(&self) -> Result<()> {
        check_name("cloned load", &self.name)?;
        if self.fingerprint.trim().is_empty() {
            return Err(Error::Invalid(format!("cloned load `{}` fingerprint must not be empty", self.name)));
        }
        Ok(())
    }
}

/// Durable metadata describing one generated curve-swept crack block in [`Model`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CrackBlockRecord {
    pub prefix: String,
    pub host_body: String,
    pub tip_mode: TipMode,
    pub cavity_face: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cavity_faces: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cavity_fingerprint: Option<CavityFingerprint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cloned_loads: Vec<ClonedLoadRef>,
}

impl CrackBlockRecord {
    /// Returns the tied cavity face names: `cavity_faces` when non-empty (Stage B2b multi-wall
    /// cavities), or `[cavity_face]` otherwise (legacy Stage B2a single-face mode).
    pub fn resolved_cavity_faces(&self) -> Vec<&str> {
        if !self.cavity_faces.is_empty() {
            self.cavity_faces.iter().map(String::as_str).collect()
        } else if !self.cavity_face.trim().is_empty() {
            vec![self.cavity_face.as_str()]
        } else {
            Vec::new()
        }
    }

    pub fn validate(&self) -> Result<()> {
        check_name("crack block", &self.prefix)?;
        if self.host_body.trim().is_empty() {
            return Err(Error::Invalid("host_body must not be empty".into()));
        }
        if self.cavity_faces.is_empty() && self.cavity_face.trim().is_empty() {
            return Err(Error::Invalid("cavity_face must not be empty".into()));
        }
        for face in &self.cavity_faces {
            if face.trim().is_empty() {
                return Err(Error::Invalid("cavity_faces entries must not be empty".into()));
            }
        }
        if let Some(fp) = &self.cavity_fingerprint {
            fp.validate()?;
        }
        self.tip_mode.validate()?;
        for load in &self.cloned_loads {
            load.validate()?;
        }
        Ok(())
    }
}

impl Model {
    /// All generated crack-block metadata records, sorted by prefix.
    pub fn crack_blocks(&self) -> &[CrackBlockRecord] {
        &self.crack_blocks
    }

    /// Look up a crack-block metadata record by prefix.
    pub fn crack_block(&self, prefix: &str) -> Option<&CrackBlockRecord> {
        self.crack_blocks.iter().find(|r| r.prefix == prefix)
    }

    /// Register a new crack-block metadata record (unique prefix, deterministic sort order).
    pub fn add_crack_block(&mut self, record: CrackBlockRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack block", &record.prefix, e))?;
        if self.crack_blocks.iter().any(|r| r.prefix == record.prefix) {
            return Err(Error::Invalid(format!("crack block `{}` already exists", record.prefix)));
        }
        if self.crack_blocks.len() >= MAX_DEFINITIONS {
            return Err(Error::Limit(format!("a model holds at most {MAX_DEFINITIONS} of each kind of definition")));
        }
        let pos = self.crack_blocks.partition_point(|r| r.prefix < record.prefix);
        self.crack_blocks.insert(pos, record);
        Ok(())
    }

    /// Replace an existing crack-block metadata record matching `record.prefix`.
    pub fn replace_crack_block(&mut self, record: CrackBlockRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack block", &record.prefix, e))?;
        let slot = self
            .crack_blocks
            .iter_mut()
            .find(|r| r.prefix == record.prefix)
            .ok_or_else(|| Error::NotFound(format!("crack block `{}`", record.prefix)))?;
        *slot = record;
        Ok(())
    }

    /// Remove the crack-block metadata record with `prefix`.
    pub fn remove_crack_block(&mut self, prefix: &str) -> Result<CrackBlockRecord> {
        let idx = self.crack_blocks.iter().position(|r| r.prefix == prefix).ok_or_else(|| Error::NotFound(format!("crack block `{prefix}`")))?;
        Ok(self.crack_blocks.remove(idx))
    }

    /// All compiled CAD cavity records, sorted by prefix.
    pub fn crack_cavities(&self) -> &[CrackCavityRecord] {
        &self.crack_cavities
    }

    /// Look up a compiled CAD cavity record by prefix.
    pub fn crack_cavity(&self, prefix: &str) -> Option<&CrackCavityRecord> {
        self.crack_cavities.iter().find(|r| r.prefix == prefix)
    }

    /// Register a new compiled CAD cavity record (unique prefix, deterministic sort order).
    pub fn add_crack_cavity(&mut self, record: CrackCavityRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack cavity", &record.prefix, e))?;
        if self.crack_cavities.iter().any(|r| r.prefix == record.prefix) {
            return Err(Error::Invalid(format!("crack cavity `{}` already exists", record.prefix)));
        }
        if self.crack_cavities.len() >= MAX_DEFINITIONS {
            return Err(Error::Limit(format!("a model holds at most {MAX_DEFINITIONS} of each kind of definition")));
        }
        let pos = self.crack_cavities.partition_point(|r| r.prefix < record.prefix);
        self.crack_cavities.insert(pos, record);
        Ok(())
    }

    /// Replace an existing compiled CAD cavity record matching `record.prefix`.
    pub fn replace_crack_cavity(&mut self, record: CrackCavityRecord) -> Result<()> {
        record.validate().map_err(|e| context("crack cavity", &record.prefix, e))?;
        let slot = self
            .crack_cavities
            .iter_mut()
            .find(|r| r.prefix == record.prefix)
            .ok_or_else(|| Error::NotFound(format!("crack cavity `{}`", record.prefix)))?;
        *slot = record;
        Ok(())
    }

    /// Remove the compiled CAD cavity record with `prefix`.
    pub fn remove_crack_cavity(&mut self, prefix: &str) -> Result<CrackCavityRecord> {
        let idx = self.crack_cavities.iter().position(|r| r.prefix == prefix).ok_or_else(|| Error::NotFound(format!("crack cavity `{prefix}`")))?;
        Ok(self.crack_cavities.remove(idx))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tip_mode_validates_keyhole_radius() {
        assert!(TipMode::CollapsedQuarterPoint.validate().is_ok());
        assert!(TipMode::CollapsedBluntingMidpoint.validate().is_ok());
        assert!(TipMode::KeyholeRootRadius(1e-5).validate().is_ok());
        for bad in [0.0, -1e-5, f64::NAN, f64::INFINITY, MAX_COORD * 2.0] {
            assert!(TipMode::KeyholeRootRadius(bad).validate().is_err(), "expected error for {bad}");
        }
        assert!(TipMode::CollapsedQuarterPoint.emits_tip_tied());
        assert!(!TipMode::CollapsedBluntingMidpoint.emits_tip_tied());
        assert!(!TipMode::KeyholeRootRadius(1e-4).emits_tip_tied());
        assert_eq!(TipMode::CollapsedQuarterPoint.radial_midside_fraction(), 0.25);
        assert_eq!(TipMode::CollapsedBluntingMidpoint.radial_midside_fraction(), 0.5);
    }

    #[test]
    fn crack_block_records_round_trip_and_back_compat() {
        // Older serialized JSON without `crack_blocks` deserializes to empty Vec.
        let legacy: Model = serde_json::from_str("{}").unwrap();
        assert!(legacy.crack_blocks().is_empty());
        let encoded_legacy = serde_json::to_string(&legacy).unwrap();
        assert!(!encoded_legacy.contains("crack_blocks"));

        let mut m = Model::default();
        let rec = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "nozzle".into(),
            tip_mode: TipMode::KeyholeRootRadius(2.5e-5),
            cavity_face: "cavity_1".into(),
            cavity_faces: vec![],
            cavity_fingerprint: None,
            cloned_loads: vec![ClonedLoadRef { name: "c1_load_p".into(), fingerprint: "deadbeef".into() }],
        };
        m.add_crack_block(rec.clone()).unwrap();
        assert!(m.add_crack_block(rec.clone()).is_err());
        assert_eq!(m.crack_block("c1"), Some(&rec));
        assert_eq!(rec.resolved_cavity_faces(), vec!["cavity_1"]);
        assert_eq!(m.definition_counts().iter().find(|(k, _)| *k == "crack_blocks"), Some(&("crack_blocks", 1)));

        let text = serde_json::to_string(&m).unwrap();
        // B2a records without B2b fields omit the new fields for v7 compatibility.
        assert!(!text.contains("cavity_faces"));
        assert!(!text.contains("cavity_fingerprint"));
        assert!(!text.contains("crack_cavities"));
        let back: Model = serde_json::from_str(&text).unwrap();
        assert_eq!(back.crack_blocks(), m.crack_blocks());

        let mut updated = rec;
        updated.tip_mode = TipMode::CollapsedQuarterPoint;
        m.replace_crack_block(updated.clone()).unwrap();
        assert_eq!(m.crack_block("c1"), Some(&updated));
        assert_eq!(m.remove_crack_block("c1").unwrap(), updated);
        assert!(m.remove_crack_block("c1").is_err());
    }

    #[test]
    fn crack_block_records_reject_hostile_inputs() {
        let mut m = Model::default();
        let bad_prefix = CrackBlockRecord {
            prefix: "1bad prefix".into(),
            host_body: "body".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cavity_faces: vec![],
            cavity_fingerprint: None,
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(bad_prefix).is_err());
        let empty_host = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "   ".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cavity_faces: vec![],
            cavity_fingerprint: None,
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(empty_host).is_err());
        let bad_rho = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "body".into(),
            tip_mode: TipMode::KeyholeRootRadius(f64::NAN),
            cavity_face: "face".into(),
            cavity_faces: vec![],
            cavity_fingerprint: None,
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(bad_rho).is_err());
        let bad_load = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "body".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "face".into(),
            cavity_faces: vec![],
            cavity_fingerprint: None,
            cloned_loads: vec![ClonedLoadRef { name: "c1_l".into(), fingerprint: "".into() }],
        };
        assert!(m.add_crack_block(bad_load).is_err());
        let bad_cavity_face_entry = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "body".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "".into(),
            cavity_faces: vec!["crack_cavity:c1:0:pos".into(), "   ".into()],
            cavity_fingerprint: None,
            cloned_loads: vec![],
        };
        assert!(m.add_crack_block(bad_cavity_face_entry).is_err());
    }

    fn sample_cavity(prefix: &str) -> CrackCavityRecord {
        CrackCavityRecord {
            prefix: prefix.into(),
            host_body: "nozzle".into(),
            plane_origin: [0.0, 0.0, 0.0],
            plane_u: [1.0, 0.0, 0.0],
            plane_v: [0.0, 0.0, 1.0],
            plane_normal: [0.0, -1.0, 0.0],
            curve_input: CrackCurveInput::Constructor {
                curve_kind: "quarter_elliptical_corner".into(),
                a: 0.01,
                c: 0.02,
                t: 0.025,
                point: [0.0, 0.0, 0.0],
                tangent: [1.0, 0.0, 0.0],
                crack_normal: [0.0, -1.0, 0.0],
            },
            biarcs: vec![
                BiarcSeg2::Line { start: [0.0, 0.0], end: [0.01, 0.0], s0: 0.0, s1: 0.01 },
                BiarcSeg2::Arc {
                    start: [0.01, 0.0],
                    end: [0.02, 0.01],
                    center: [0.01, 0.01],
                    radius: 0.01,
                    sweep_rad: std::f64::consts::FRAC_PI_2,
                    s0: 0.01,
                    s1: 0.01 + 0.01 * std::f64::consts::FRAC_PI_2,
                },
            ],
            r_box: 0.002,
            eps_slit: 5e-5,
            delta_out: 0.001,
            d_buf: 0.00185,
            wake_polygon: vec![[0.0, 0.0], [0.02, 0.0], [0.02, -0.005], [0.0, -0.005]],
            wall_descriptors: vec![CavityWallDescriptor {
                face_label: format!("crack_cavity:{prefix}:0:pos"),
                s0: 0.0,
                s1: 0.01,
                geometry: CavityWallGeometry::Plane { origin: [0.0, 0.002, 0.0], normal: [0.0, -1.0, 0.0] },
            }],
            fingerprint: CavityFingerprint { volume_delta: 3.98e-7, cavity_face_count: 34, wake_face_count: 2, surface_checksum: 0xDEAD_BEEF },
        }
    }

    #[test]
    fn crack_cavity_records_round_trip_and_sort_order() {
        let legacy: Model = serde_json::from_str("{}").unwrap();
        assert!(legacy.crack_cavities().is_empty());

        let mut m = Model::default();
        let c2 = sample_cavity("c2");
        let c1 = sample_cavity("c1");
        m.add_crack_cavity(c2.clone()).unwrap();
        m.add_crack_cavity(c1.clone()).unwrap();
        assert!(m.add_crack_cavity(c1.clone()).is_err());
        assert_eq!(m.crack_cavities().iter().map(|r| r.prefix.as_str()).collect::<Vec<_>>(), vec!["c1", "c2"]);
        assert_eq!(m.crack_cavity("c1"), Some(&c1));
        assert_eq!(m.definition_counts().iter().find(|(k, _)| *k == "crack_cavities"), Some(&("crack_cavities", 2)));

        let text = serde_json::to_string(&m).unwrap();
        let back: Model = serde_json::from_str(&text).unwrap();
        assert_eq!(back.crack_cavities(), m.crack_cavities());

        let mut updated = c1;
        updated.r_box = 0.0025;
        m.replace_crack_cavity(updated.clone()).unwrap();
        assert_eq!(m.crack_cavity("c1"), Some(&updated));
        assert_eq!(m.remove_crack_cavity("c1").unwrap(), updated);
        assert!(m.remove_crack_cavity("c1").is_err());
    }

    #[test]
    fn crack_cavity_records_reject_invalid_inputs() {
        // Non-orthonormal basis.
        let mut bad = sample_cavity("c1");
        bad.plane_v = [0.5, 0.0, 0.5];
        assert!(bad.validate().is_err());

        // Left-handed basis.
        let mut bad = sample_cavity("c1");
        bad.plane_normal = [0.0, 1.0, 0.0];
        assert!(bad.validate().is_err());

        // Empty biarcs / exceeding MAX_BIARC_SEGMENTS.
        let mut bad = sample_cavity("c1");
        bad.biarcs.clear();
        assert!(bad.validate().is_err());
        let mut bad = sample_cavity("c1");
        bad.biarcs = vec![BiarcSeg2::Line { start: [0.0, 0.0], end: [0.01, 0.0], s0: 0.0, s1: 0.01 }; MAX_BIARC_SEGMENTS + 1];
        assert!(bad.validate().is_err());

        // Points curve exceeding MAX_CRACK_CURVE_POINTS.
        let mut bad = sample_cavity("c1");
        bad.curve_input = CrackCurveInput::Points {
            points: vec![[0.0, 0.0, 0.0]; MAX_CRACK_CURVE_POINTS + 1],
            start_tangent: None,
            end_tangent: None,
            closed: false,
            wake_polygon: None,
        };
        assert!(bad.validate().is_err());

        // Non-positive dimensions.
        let mut bad = sample_cavity("c1");
        bad.eps_slit = 0.0;
        assert!(bad.validate().is_err());
        let mut bad = sample_cavity("c1");
        bad.d_buf = f64::NAN;
        assert!(bad.validate().is_err());

        // Bad wall normal.
        let mut bad = sample_cavity("c1");
        bad.wall_descriptors[0].geometry = CavityWallGeometry::Plane { origin: [0.0, 0.0, 0.0], normal: [2.0, 0.0, 0.0] };
        assert!(bad.validate().is_err());

        // Negative fingerprint volume_delta.
        let mut bad = sample_cavity("c1");
        bad.fingerprint.volume_delta = -1.0;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn resolved_cavity_faces_prefers_multi_wall_list() {
        let rec = CrackBlockRecord {
            prefix: "c1".into(),
            host_body: "nozzle".into(),
            tip_mode: TipMode::CollapsedQuarterPoint,
            cavity_face: "legacy_face".into(),
            cavity_faces: vec!["crack_cavity:c1:0:pos".into(), "crack_cavity:c1:0:neg".into()],
            cavity_fingerprint: Some(CavityFingerprint { volume_delta: 1e-6, cavity_face_count: 2, wake_face_count: 2, surface_checksum: 42 }),
            cloned_loads: vec![],
        };
        assert_eq!(rec.resolved_cavity_faces(), vec!["crack_cavity:c1:0:pos", "crack_cavity:c1:0:neg"]);
    }
}
