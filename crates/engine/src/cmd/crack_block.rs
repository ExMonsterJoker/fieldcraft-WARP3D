//! Curve-swept `Hex20`/`Hex20R` crack-block command (`mesh.crack_block`).
//!
//! Unlike the body-replacing parametric templates in [`super::crack`], `mesh.crack_block`
//! appends a Darboux-framed crack block anchored to a host body/face (and optional pre-cut
//! smooth analytic `FaceSurface` cavity wall with 0–2 intersecting bore faces), transfers
//! supported host face loads and coplanar symmetry BCs onto exposed exterior `Quad8` faces,
//! emits caller-prefixed sets (`<prefix>_front`, `<prefix>_ring_*`, `<prefix>_cavity_tie_*`,
//! `<prefix>_tip_tied`), and records durable [`CrackBlockRecord`] metadata on [`Model`].
//!
//! `mesh.crack_block` is intentionally **not** registered in [`super::replace::MESHERS`];
//! invalidation is handled via [`Session::mesh_outdated`] and prefix-scoped `replace: true`
//! cleanup mirrors `remove_cut_ties` in [`super::cells`].

use std::collections::{BTreeMap, BTreeSet};

use fieldcraft_geometry::cavity::{matches_cavity_face, matches_wake_face};
use fieldcraft_mesh::crack::{
    AnalyticSurface, BoreSurfaceSpec, CavityBoxSpec, CrackBlockParams, CrackFrontCurve, MAX_BORE_FACES, MAX_CORE_TO_BOX_RATIO,
    MAX_CRACK_ELEMENTS_WASM, MIN_TRANSITION_RINGS, compute_ring_radii, embedded_elliptical, estimate_crack_block_elements, full_box_sector_split,
    generate_crack_block, max_crack_elements, quarter_elliptical_corner, semi_elliptical_surface, through_wall,
};
use fieldcraft_model::units::Quantity;
use fieldcraft_model::{
    BiarcSeg2, BoundaryCondition, ClonedLoadRef, CrackBlockRecord, CrackCavityRecord, ElementFace, ElementKind, Entity, GeometryRef, Load, Model,
    Procedure, Set, Target, Tie, TipMode, check_name, suggest_name,
};
use fracture_engine::{DEFAULT_ELASTIC_DOMAIN_RINGS, DEFAULT_EPFM_DOMAIN_RINGS};
use serde_json::{Value, json};

use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

use super::mesh::analytic_surface;
use super::solve::analytic_in_model;

/// B1/B2a failure gate for initial mortar-tie normal gap normalized by minimum element size.
pub const MAX_NORMAL_GAP_OVER_H: f64 = 2.0e-5;
/// Collinearity sine threshold when projecting `tangent` into the anchor face tangent plane.
const MIN_SIN_ANGLE: f64 = 1.0e-6; // unit-factors: dimensionless sine of angle
/// Default explicit tie position tolerance fraction of `h_min` (within B1 guideline `0.01..0.05`).
const DEFAULT_TIE_TOL_FRACTION: f64 = 0.02;
/// Angle threshold for the free-surface corner-singularity advisory (degrees).
const CORNER_SINGULARITY_DEG: f64 = 5.0;

pub const CRACK_BLOCK: CommandSpec = CommandSpec {
    id: "mesh.crack_block",
    label: "Curve-Swept Crack Block",
    params: r#"{"prefix": "c1", "replace"?: false, "body"?: "Nozzle", "face"?: "F1", "point": [0, 0, 0], "tangent": [1, 0, 0], "crack_normal"?: [0, 1, 0], "cavity_face"?: "Cavity", "bore_faces"?: ["Bore1", "Bore2"], "constructor": "semi_elliptical_surface|quarter_elliptical_corner|embedded_elliptical|through_wall", "dimensions": {"a": length, "c"?: length, "t"?: length}, "tip_mode"?: "collapsed_quarter_point|collapsed_blunting_midpoint|keyhole_root_radius", "rho_0"?: length, "integration"?: "full|reduced", "r_tube"?: length, "n_rings"?: 6, "ring_grading"?: 1.8, "n_sectors"?: 8, "n_phi"?: 20, "phi_clustering"?: 1.75, "crack_face_pressure"?: pressure, "position_tolerance"?: length} — appends a Darboux-framed Hex20/Hex20R crack block anchored to a host body/face (and optional pre-cut analytic cavity with 0-2 intersecting bore faces). Enforces max_normal_gap_over_h <= 2e-5 when `cavity_face` is supplied, emits caller-prefixed sets and explicit mortar ties, transfers supported face loads (Pressure, Convection, Traction, SurfaceFlux, Radiation; warns on HydrostaticPressure/BearingLoad) and coplanar symmetry Displacement BCs, records `CrackBlockRecord` metadata, and supports prefix-scoped idempotent `replace: true` cleanup"#,
    form: Some(super::forms::CRACK_BLOCK),
    kind: CommandKind::Model,
    requires: &[],
    run: generate,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConstructorKind {
    SemiEllipticalSurface,
    QuarterEllipticalCorner,
    EmbeddedElliptical,
    ThroughWall,
}

#[derive(Debug, Clone)]
enum FaceRef {
    Name(String),
    Index(usize),
}

struct ParsedArgs {
    prefix: String,
    replace: bool,
    body: Option<String>,
    face: Option<FaceRef>,
    point: [f64; 3],
    tangent: [f64; 3],
    crack_normal: Option<[f64; 3]>,
    cavity_face: Option<FaceRef>,
    bore_faces: Vec<FaceRef>,
    constructor: ConstructorKind,
    a: f64,
    c: Option<f64>,
    t: Option<f64>,
    tip_mode: TipMode,
    integration: &'static str,
    r_tube: Option<f64>,
    n_rings: usize,
    ring_grading: f64,
    n_sectors: usize,
    n_phi: usize,
    phi_clustering: f64,
    crack_face_pressure: Option<f64>,
    position_tolerance: Option<f64>,
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn unit3(a: [f64; 3]) -> Option<[f64; 3]> {
    if !a.iter().all(|c| c.is_finite()) {
        return None;
    }
    let l = norm3(a);
    (l > 0.0 && l.is_finite()).then(|| [a[0] / l, a[1] / l, a[2] / l])
}

fn parse_face_ref(v: &Value, key: &str) -> Result<FaceRef> {
    if let Some(s) = v.as_str() {
        let trimmed = s.trim();
        if trimmed.is_empty() {
            return Err(EngineError::invalid(key, "face name must not be empty"));
        }
        Ok(FaceRef::Name(trimmed.to_string()))
    } else if let Some(u) = v.as_u64() {
        let idx = usize::try_from(u).map_err(|_| EngineError::invalid(key, "face index out of range"))?;
        Ok(FaceRef::Index(idx))
    } else {
        Err(EngineError::invalid(key, "must be a face name (string) or 0-based face index (integer)"))
    }
}

fn parse_opt_finite(p: &Value, key: &str) -> Result<Option<f64>> {
    let Some(v) = p.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let x = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| EngineError::invalid(key, "must be a finite number"))?;
    Ok(Some(x))
}

fn parse_opt_si_quantity(p: &Value, key: &str, q: Quantity) -> Result<Option<f64>> {
    let Some(v) = p.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let si = crate::units::read(v, q, crate::units::si())
        .ok_or_else(|| EngineError::invalid(key, "must be a finite number or unit-tagged string"))?
        .map_err(|e| EngineError::invalid(key, e.to_string()))?;
    if !si.is_finite() {
        return Err(EngineError::invalid(key, "must be finite"));
    }
    Ok(Some(si))
}

fn parse_usize(p: &Value, key: &str, default: usize) -> Result<usize> {
    let Some(v) = p.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    let n = v.as_u64().ok_or_else(|| EngineError::invalid(key, "must be a positive integer"))?;
    usize::try_from(n).map_err(|_| EngineError::invalid(key, "integer out of range"))
}

fn parse_xyz_finite(v: &Value, key: &str) -> Result<[f64; 3]> {
    let Some(arr) = v.as_array() else {
        return Err(EngineError::invalid(key, "must be [x, y, z]"));
    };
    let [x, y, z] = arr.as_slice() else {
        return Err(EngineError::invalid(key, "must have exactly 3 coordinates"));
    };
    let out = [
        x.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(key, "coordinates must be finite numbers"))?,
        y.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(key, "coordinates must be finite numbers"))?,
        z.as_f64().filter(|c| c.is_finite()).ok_or_else(|| EngineError::invalid(key, "coordinates must be finite numbers"))?,
    ];
    Ok(out)
}

fn parse_args(p: &Value, cavity: Option<&CrackCavityRecord>) -> Result<ParsedArgs> {
    let prefix_raw = p
        .get("prefix")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| super::wrong(p, "prefix", crate::schema::ProblemKind::NotAName))?;
    check_name("crack block", prefix_raw)?;
    let prefix = prefix_raw.to_string();

    let replace = match p.get("replace") {
        None | Some(Value::Null) => false,
        Some(v) => v.as_bool().ok_or_else(|| EngineError::invalid("replace", "must be true or false"))?,
    };

    let body = match p.get("body") {
        None | Some(Value::Null) => cavity.map(|c| c.host_body.clone()),
        Some(v) => {
            let s = v.as_str().map(str::trim).filter(|s| !s.is_empty()).ok_or_else(|| EngineError::invalid("body", "must be a non-empty name"))?;
            Some(s.to_string())
        }
    };

    let face = match p.get("face") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_face_ref(v, "face")?),
    };

    let point = match (p.get("point"), cavity) {
        (Some(v), _) if !v.is_null() => parse_xyz_finite(v, "point")?,
        (_, Some(c)) => c.plane_origin,
        _ => return Err(super::wrong(p, "point", crate::schema::ProblemKind::NotAVector { len: 3 })),
    };
    let tangent = match (p.get("tangent"), cavity) {
        (Some(v), _) if !v.is_null() => parse_xyz_finite(v, "tangent")?,
        (_, Some(c)) => c.plane_u,
        _ => return Err(super::wrong(p, "tangent", crate::schema::ProblemKind::NotAVector { len: 3 })),
    };
    let crack_normal = match p.get("crack_normal") {
        None | Some(Value::Null) => cavity.map(|c| c.plane_normal),
        Some(v) => Some(parse_xyz_finite(v, "crack_normal")?),
    };

    let cavity_face = match p.get("cavity_face") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_face_ref(v, "cavity_face")?),
    };

    let bore_faces = match p.get("bore_faces") {
        None | Some(Value::Null) => Vec::new(),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| EngineError::invalid("bore_faces", "must be an array of face names or indices"))?;
            if arr.len() > MAX_BORE_FACES {
                return Err(EngineError::invalid("bore_faces", format!("Stage B2a supports at most {MAX_BORE_FACES} bore faces, got {}", arr.len())));
            }
            arr.iter().enumerate().map(|(i, item)| parse_face_ref(item, &format!("bore_faces/{i}"))).collect::<Result<Vec<_>>>()?
        }
    };

    let constructor = match p.get("constructor").and_then(Value::as_str).unwrap_or("semi_elliptical_surface") {
        "semi_elliptical_surface" => ConstructorKind::SemiEllipticalSurface,
        "quarter_elliptical_corner" => ConstructorKind::QuarterEllipticalCorner,
        "embedded_elliptical" => ConstructorKind::EmbeddedElliptical,
        "through_wall" => ConstructorKind::ThroughWall,
        other => {
            return Err(EngineError::invalid(
                "constructor",
                format!(
                    "unknown constructor `{other}`; expected semi_elliptical_surface, quarter_elliptical_corner, embedded_elliptical, or through_wall"
                ),
            ));
        }
    };

    let (a, c, t) = if let Some(dims) = p.get("dimensions").and_then(Value::as_object) {
        let a = dims.get("a").and_then(Value::as_f64).filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| {
            EngineError::param(
                "dimensions/a",
                if dims.get("a").is_none_or(Value::is_null) { crate::schema::ProblemKind::Required } else { crate::schema::ProblemKind::NotANumber },
            )
        })?;
        let c = match dims.get("c") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .ok_or_else(|| EngineError::invalid("dimensions/c", "must be a finite positive length"))?,
            ),
        };
        let t = match dims.get("t") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|x| x.is_finite() && *x > 0.0)
                    .ok_or_else(|| EngineError::invalid("dimensions/t", "must be a finite positive length"))?,
            ),
        };
        if constructor != ConstructorKind::ThroughWall && c.is_none() {
            return Err(EngineError::invalid("dimensions/c", "is required for elliptic crack constructors"));
        }
        (a, c, t)
    } else if let Some(cav) = cavity {
        (cav.r_box, Some(cav.r_box), None)
    } else {
        return Err(super::wrong(p, "dimensions", crate::schema::ProblemKind::Required));
    };

    let rho_0 = parse_opt_si_quantity(p, "rho_0", Quantity::Length)?;
    let tip_mode = match p.get("tip_mode").and_then(Value::as_str).unwrap_or("collapsed_quarter_point") {
        "collapsed_quarter_point" => TipMode::CollapsedQuarterPoint,
        "collapsed_blunting_midpoint" => TipMode::CollapsedBluntingMidpoint,
        "keyhole_root_radius" => {
            let r = rho_0.ok_or_else(|| EngineError::invalid("rho_0", "is required when `tip_mode` is `keyhole_root_radius`"))?;
            let tm = TipMode::KeyholeRootRadius(r);
            tm.validate()?;
            tm
        }
        other => {
            return Err(EngineError::invalid(
                "tip_mode",
                format!("unknown tip_mode `{other}`; expected collapsed_quarter_point, collapsed_blunting_midpoint, or keyhole_root_radius"),
            ));
        }
    };

    let default_integration = match tip_mode {
        TipMode::CollapsedBluntingMidpoint => "reduced",
        TipMode::CollapsedQuarterPoint | TipMode::KeyholeRootRadius(_) => "full",
    };
    let integration = match p.get("integration").and_then(Value::as_str).unwrap_or(default_integration) {
        "full" => "full",
        "reduced" => "reduced",
        other => return Err(EngineError::invalid("integration", format!("unknown integration `{other}`; expected `full` or `reduced`"))),
    };

    let r_tube = parse_opt_si_quantity(p, "r_tube", Quantity::Length)?;
    if let Some(rt) = r_tube
        && rt <= 0.0
    {
        return Err(EngineError::invalid("r_tube", "must be positive"));
    }

    let n_rings = parse_usize(p, "n_rings", 6)?;
    let ring_grading = parse_opt_finite(p, "ring_grading")?.unwrap_or(1.8);
    let n_sectors = parse_usize(p, "n_sectors", 8)?;
    let n_phi = parse_usize(p, "n_phi", 20)?;
    let phi_clustering = parse_opt_finite(p, "phi_clustering")?.unwrap_or(1.75);
    let crack_face_pressure = parse_opt_si_quantity(p, "crack_face_pressure", Quantity::Pressure)?;
    let position_tolerance = parse_opt_si_quantity(p, "position_tolerance", Quantity::Length)?;
    if let Some(tol) = position_tolerance
        && tol <= 0.0
    {
        return Err(EngineError::invalid("position_tolerance", "must be positive"));
    }

    Ok(ParsedArgs {
        prefix,
        replace,
        body,
        face,
        point,
        tangent,
        crack_normal,
        cavity_face,
        bore_faces,
        constructor,
        a,
        c,
        t,
        tip_mode,
        integration,
        r_tube,
        n_rings,
        ring_grading,
        n_sectors,
        n_phi,
        phi_clustering,
        crack_face_pressure,
        position_tolerance,
    })
}

fn resolve_body_face(s: &Session, body: &str, face_ref: &FaceRef) -> Result<(usize, String, Option<AnalyticSurface>)> {
    let shape = s
        .design
        .as_ref()
        .and_then(|d| d.body(body))
        .ok_or_else(|| EngineError::Params(format!("host body `{body}` not found in the open design")))?;
    let faces = shape.faces();
    let idx = match face_ref {
        FaceRef::Name(name) => {
            faces.iter().position(|f| f.name == *name).ok_or_else(|| EngineError::Params(format!("face `{name}` not found on host body `{body}`")))?
        }
        FaceRef::Index(i) => {
            if *i >= faces.len() {
                return Err(EngineError::Params(format!("face index {i} out of range for host body `{body}` ({} faces)", faces.len())));
            }
            *i
        }
    };
    let name = faces.get(idx).map(|f| f.name.clone()).ok_or_else(|| EngineError::Params(format!("face index {idx} missing on `{body}`")))?;
    let surfaces = shape.face_surfaces()?;
    let analytic = surfaces.get(idx).copied().flatten().map(analytic_surface).map(analytic_in_model);
    Ok((idx, name, analytic))
}

fn derive_anchor_frame(s: &Session, args: &ParsedArgs) -> Result<([f64; 3], [f64; 3], Option<[f64; 3]>)> {
    let t_raw = unit3(args.tangent).ok_or_else(|| EngineError::invalid("tangent", "must be finite and non-zero"))?;
    let mut n_surf = None;
    if let (Some(body), Some(face_ref)) = (args.body.as_deref(), args.face.as_ref()) {
        let (_, face_name, analytic) = resolve_body_face(s, body, face_ref)?;
        if let Some(surf) = analytic {
            n_surf = surf.normal_at(args.point).and_then(unit3);
            if n_surf.is_none() {
                return Err(EngineError::Params(format!(
                    "could not derive surface normal on face `{face_name}` of body `{body}` at {:?}",
                    args.point
                )));
            }
        } else if args.crack_normal.is_none() {
            return Err(EngineError::Params(format!(
                "anchor face `{face_name}` of body `{body}` has no analytic surface; pass `crack_normal` explicitly"
            )));
        }
    }

    let (t_in_plane, n_crack) = if let Some(ns) = n_surf {
        let d = dot3(t_raw, ns);
        let proj = [t_raw[0] - d * ns[0], t_raw[1] - d * ns[1], t_raw[2] - d * ns[2]];
        let mag = norm3(proj);
        if !mag.is_finite() || mag < MIN_SIN_ANGLE {
            return Err(EngineError::invalid("tangent", "is collinear with the anchor face surface normal"));
        }
        let t_u = [proj[0] / mag, proj[1] / mag, proj[2] / mag];
        let nc = if let Some(explicit) = args.crack_normal {
            unit3(explicit).ok_or_else(|| EngineError::invalid("crack_normal", "must be finite and non-zero"))?
        } else {
            unit3(cross3(ns, t_u)).ok_or_else(|| EngineError::Params("failed to derive crack_normal = n_surf x tangent".into()))?
        };
        (t_u, nc)
    } else {
        let nc =
            unit3(args.crack_normal.unwrap_or([0.0, 1.0, 0.0])).ok_or_else(|| EngineError::invalid("crack_normal", "must be finite and non-zero"))?;
        let d = dot3(t_raw, nc);
        let proj = [t_raw[0] - d * nc[0], t_raw[1] - d * nc[1], t_raw[2] - d * nc[2]];
        let mag = norm3(proj);
        if !mag.is_finite() || mag < MIN_SIN_ANGLE {
            return Err(EngineError::invalid("tangent", "is collinear with crack_normal"));
        }
        ([proj[0] / mag, proj[1] / mag, proj[2] / mag], nc)
    };

    Ok((t_in_plane, n_crack, n_surf))
}

fn tip_mode_str(mode: TipMode) -> &'static str {
    match mode {
        TipMode::CollapsedQuarterPoint => "collapsed_quarter_point",
        TipMode::CollapsedBluntingMidpoint => "collapsed_blunting_midpoint",
        TipMode::KeyholeRootRadius(_) => "keyhole_root_radius",
    }
}

/// Deterministic FNV-1a 64-bit hex fingerprint of a serialized [`Load`].
fn load_fingerprint(load: &Load) -> String {
    let bytes = serde_json::to_vec(load).unwrap_or_default();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

fn prefix_matches(name: &str, prefix: &str) -> bool {
    name.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('_'))
}

fn has_existing_prefix_entities(model: &Model, prefix: &str) -> bool {
    model.crack_block(prefix).is_some()
        || model.ties().keys().any(|n| prefix_matches(n, prefix))
        || model.sets().keys().any(|n| prefix_matches(n, prefix))
        || model.loads().keys().any(|n| prefix_matches(n, prefix))
        || model.boundary_conditions().keys().any(|n| prefix_matches(n, prefix))
}

fn detach_load_from_steps(model: &mut Model, load_name: &str) -> Result<()> {
    let updates: Vec<_> = model.steps().iter().filter(|st| st.loads.iter().any(|n| n == load_name)).cloned().collect();
    for mut st in updates {
        st.loads.retain(|n| n != load_name);
        model.replace_step(st)?;
    }
    Ok(())
}

fn detach_bc_from_steps(model: &mut Model, bc_name: &str) -> Result<()> {
    let updates: Vec<_> = model.steps().iter().filter(|st| st.boundary_conditions.iter().any(|n| n == bc_name)).cloned().collect();
    for mut st in updates {
        st.boundary_conditions.retain(|n| n != bc_name);
        model.replace_step(st)?;
    }
    Ok(())
}

fn attach_load_to_steps(model: &mut Model, load_name: &str, pred: impl Fn(&fieldcraft_model::Step) -> bool) -> Result<()> {
    let updates: Vec<_> = model.steps().iter().filter(|st| pred(st) && !st.loads.iter().any(|n| n == load_name)).cloned().collect();
    for mut st in updates {
        st.loads.insert(load_name.to_string());
        model.replace_step(st)?;
    }
    Ok(())
}

fn attach_bc_to_steps(model: &mut Model, bc_name: &str, pred: impl Fn(&fieldcraft_model::Step) -> bool) -> Result<()> {
    let updates: Vec<_> = model.steps().iter().filter(|st| pred(st) && !st.boundary_conditions.iter().any(|n| n == bc_name)).cloned().collect();
    for mut st in updates {
        st.boundary_conditions.insert(bc_name.to_string());
        model.replace_step(st)?;
    }
    Ok(())
}

/// Prefix-scoped cleanup following the `remove_cut_ties` pattern in `cmd/cells.rs`:
/// checks `CrackBlockRecord::cloned_loads` fingerprints for user edits, removes only
/// `<prefix>_*` ties/loads/BCs/sets/elements/orphaned-nodes and the metadata record.
fn cleanup_prefix(model: &mut Model, prefix: &str, warnings: &mut Vec<String>) -> Result<bool> {
    let record = model.crack_block(prefix).cloned();
    if let Some(rec) = &record {
        for cloned in &rec.cloned_loads {
            if let Some(cur) = model.load(&cloned.name)
                && load_fingerprint(cur) != cloned.fingerprint
            {
                warnings.push(format!(
                    "warning: cloned load `{}` for crack block `{prefix}` was modified since generation and will be overwritten",
                    cloned.name
                ));
            }
        }
    }

    let existed = record.is_some() || has_existing_prefix_entities(model, prefix);
    if !existed {
        return Ok(false);
    }

    // Collect elements and nodes belonging to this crack block before removing its sets.
    let mut block_elements: BTreeSet<u32> = BTreeSet::new();
    let mut block_nodes: BTreeSet<u32> = BTreeSet::new();
    let ring_prefix = format!("{prefix}_ring_");
    for (name, set) in model.sets() {
        if !prefix_matches(name, prefix) {
            continue;
        }
        if name.starts_with(&ring_prefix) {
            block_elements.extend(set.elements.iter().copied());
        }
        block_nodes.extend(set.nodes.iter().copied());
        for ef in &set.faces {
            if name.starts_with(&ring_prefix) || name == &format!("{prefix}_crack_face") || name == &format!("{prefix}_cavity_tie_secondary") {
                block_elements.insert(ef.element);
            }
        }
    }
    for &eid in &block_elements {
        if let Some(elem) = model.element(eid) {
            block_nodes.extend(elem.nodes.iter().copied());
        }
    }

    // 1. Remove prefix-scoped ties first (like `remove_cut_ties`).
    let stale_ties: Vec<String> = model.ties().keys().filter(|n| prefix_matches(n, prefix)).cloned().collect();
    for tie in stale_ties {
        model.remove_tie(&tie)?;
    }

    // 2. Remove prefix-scoped loads (and detach from steps).
    let stale_loads: Vec<String> = model.loads().keys().filter(|n| prefix_matches(n, prefix)).cloned().collect();
    for load in &stale_loads {
        detach_load_from_steps(model, load)?;
        let _ = model.remove_load(load);
    }

    // 3. Remove prefix-scoped boundary conditions (and detach from steps).
    let stale_bcs: Vec<String> = model.boundary_conditions().keys().filter(|n| prefix_matches(n, prefix)).cloned().collect();
    for bc in &stale_bcs {
        detach_bc_from_steps(model, bc)?;
        let _ = model.remove_boundary_condition(bc);
    }

    // 4. Remove prefix-scoped sets (only when no unrelated user entity references them).
    let stale_sets: Vec<String> = model.sets().keys().filter(|n| prefix_matches(n, prefix)).cloned().collect();
    for set_name in stale_sets {
        let users = model.set_users(&set_name);
        if users.is_empty() {
            let _ = model.remove_set(&set_name);
        } else {
            return Err(EngineError::Params(format!(
                "cannot replace crack block `{prefix}`: set `{set_name}` is referenced by {}",
                users.join(", ")
            )));
        }
    }

    // 5. Remove crack-block elements and any nodes no longer used by remaining elements.
    for eid in &block_elements {
        let _ = model.remove_element(*eid);
    }
    let mut still_used: BTreeSet<u32> = BTreeSet::new();
    for elem in model.elements().values() {
        still_used.extend(elem.nodes.iter().copied());
    }
    for nid in block_nodes {
        if !still_used.contains(&nid) {
            let _ = model.remove_node(nid);
        }
    }

    // 6. Remove durable metadata record.
    if record.is_some() {
        let _ = model.remove_crack_block(prefix);
    }
    Ok(true)
}

/// Collects host mesh element faces belonging to `(body, face_name)` from classification tags.
fn host_faces_for_geometry_face(model: &Model, body: &str, face_name: &str) -> Vec<ElementFace> {
    let target_ref = match GeometryRef::face(body, face_name) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let matching_tags: BTreeSet<u32> = model.classification().tags_selected_by(&target_ref).into_iter().collect();
    if matching_tags.is_empty() {
        return Vec::new();
    }
    let mut faces = Vec::new();
    for (&eid, tags) in model.classification().elements() {
        for (&face_no, &tag) in &tags.faces {
            if matching_tags.contains(&tag) {
                faces.push(ElementFace { element: eid, face: face_no });
            }
        }
    }
    faces.sort();
    faces.dedup();
    faces
}

fn min_face_corner_edge_sq(model: &Model, ef: &ElementFace) -> Option<f64> {
    let elem = model.element(ef.element)?;
    let face_idx = usize::from(ef.face).checked_sub(1)?;
    let local_face = elem.kind.faces().get(face_idx)?;
    let corners = match local_face.len() {
        6 => 3,
        8 => 4,
        n => n,
    };
    let mut face_min_sq = f64::INFINITY;
    for i in 0..corners {
        let (Some(&la), Some(&lb)) = (local_face.get(i), local_face.get((i + 1) % corners)) else { continue };
        let (Some(&na), Some(&nb)) = (elem.nodes.get(la), elem.nodes.get(lb)) else { continue };
        let (Some(pa), Some(pb)) = (model.node(na).map(|n| n.xyz), model.node(nb).map(|n| n.xyz)) else { continue };
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let dz = pb[2] - pa[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2.is_finite() && d2 > 0.0 && d2 < face_min_sq {
            face_min_sq = d2;
        }
    }
    face_min_sq.is_finite().then_some(face_min_sq)
}

fn minimum_face_edge_length(model: &Model, faces: &[ElementFace]) -> Option<f64> {
    faces.iter().filter_map(|ef| min_face_corner_edge_sq(model, ef)).reduce(f64::min).map(f64::sqrt)
}

/// Returns the median of per-face minimum corner edge lengths (`median_f(min_{e in f} len(e))`).
///
/// Immune to isolated sliver slices (up to 49% of faces) without inflating short-edge scale on
/// high-aspect-ratio cracks where every face has one short circumferential edge.
fn robust_face_edge_length(model: &Model, faces: &[ElementFace]) -> Option<f64> {
    let mut face_mins: Vec<f64> = faces.iter().filter_map(|ef| min_face_corner_edge_sq(model, ef).map(f64::sqrt)).collect();
    if face_mins.is_empty() {
        return None;
    }
    face_mins.sort_by(f64::total_cmp);
    let mid = face_mins.len() / 2;
    if face_mins.len().is_multiple_of(2) { Some(0.5 * (face_mins[mid - 1] + face_mins[mid])) } else { Some(face_mins[mid]) }
}

/// Maximum fraction of `eps_slit` allowed for auto-computed cavity mortar tie `position_tolerance`
/// so ties never bridge across the `2 * eps_slit` wake slit.
const MAX_TIE_TOL_SLIT_RATIO: f64 = 0.4;

fn cavity_tie_position_tolerance(
    explicit_override: Option<f64>,
    model: &Model,
    tie_sec_faces: &[ElementFace],
    host_cavity_edge_size: Option<f64>,
    h_ref: f64,
    cavity_eps_slit: Option<f64>,
) -> f64 {
    if let Some(tol) = explicit_override {
        return tol;
    }
    if let Some(eps_slit) = cavity_eps_slit {
        let h_robust = robust_face_edge_length(model, tie_sec_faces).or(host_cavity_edge_size).unwrap_or(h_ref);
        let raw_tol = (DEFAULT_TIE_TOL_FRACTION * h_robust).max(1.0e-12);
        raw_tol.min(MAX_TIE_TOL_SLIT_RATIO * eps_slit)
    } else {
        let h_min = host_cavity_edge_size.or_else(|| minimum_face_edge_length(model, tie_sec_faces)).unwrap_or(h_ref);
        (DEFAULT_TIE_TOL_FRACTION * h_min).max(1.0e-12)
    }
}

fn set_targets_any_patch(model: &Model, set_name: &str, patches: &[(String, String)], patch_faces: &BTreeSet<ElementFace>) -> bool {
    let Some(set) = model.set(set_name) else { return false };
    for g in &set.geometry {
        if let Entity::Face(fname) = &g.entity
            && patches.iter().any(|(b, f)| b == &g.body && (f == fname || g.selects(&GeometryRef::face(b, f).unwrap_or_else(|_| g.clone()))))
        {
            return true;
        }
    }
    if !patch_faces.is_empty() && set.faces.iter().any(|ef| patch_faces.contains(ef)) {
        return true;
    }
    false
}

/// Computes newly exposed exterior `Quad8` faces on the crack block near a bore surface or
/// outer tie skin (used as the target for transferred host face loads).
fn crack_block_faces_on_surface(
    points: &[[f64; 3]],
    elements: &[[u32; 20]],
    elem_base: u32,
    surface: &AnalyticSurface,
    tol: f64,
) -> Vec<ElementFace> {
    let mut out = Vec::new();
    let hex_faces = ElementKind::Hex20.faces();
    for (ei, conn) in elements.iter().enumerate() {
        for (fi, local) in hex_faces.iter().enumerate() {
            let on_surf = local.iter().take(4).all(|&idx| {
                let p = points[conn[idx] as usize];
                surface.project(p).is_some_and(|q| norm3([p[0] - q[0], p[1] - q[1], p[2] - q[2]]) <= tol)
            });
            if on_surf {
                out.push(ElementFace { element: elem_base + (ei as u32), face: (fi + 1) as u8 });
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

fn clone_load_for_set(load: &Load, target_set: &str) -> Option<Load> {
    match load {
        Load::Pressure { magnitude, .. } => Some(Load::Pressure { set: target_set.to_string(), magnitude: *magnitude }),
        Load::Convection { film, sink, .. } => Some(Load::Convection { set: target_set.to_string(), film: *film, sink: *sink }),
        Load::Traction { vector, .. } => Some(Load::Traction { set: target_set.to_string(), vector: *vector }),
        Load::SurfaceFlux { flux, .. } => Some(Load::SurfaceFlux { set: target_set.to_string(), flux: *flux }),
        Load::Radiation { emissivity, ambient, .. } => {
            Some(Load::Radiation { set: target_set.to_string(), emissivity: *emissivity, ambient: *ambient })
        }
        _ => None,
    }
}

fn unique_prefixed_name(prefix: &str, kind: &str, orig: &str, taken: &BTreeSet<String>) -> String {
    let raw = format!("{prefix}_{kind}_{orig}");
    let base = suggest_name(&raw).unwrap_or_else(|| format!("{prefix}_{kind}"));
    if !taken.contains(&base) {
        return base;
    }
    for i in 2..1000 {
        let cand = format!("{base}_{i}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
    format!("{prefix}_{kind}_x")
}

fn transfer_host_loads(
    model: &mut Model,
    prefix: &str,
    patches: &[(String, String)],
    patch_faces: &BTreeSet<ElementFace>,
    default_ext_set: &str,
    bore_ext_sets: &[(String, String)],
    warnings: &mut Vec<String>,
) -> Result<(Vec<String>, Vec<ClonedLoadRef>)> {
    if patches.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let existing_loads: Vec<(String, Load)> =
        model.loads().iter().filter(|(name, _)| !prefix_matches(name, prefix)).map(|(n, l)| (n.clone(), l.clone())).collect();

    let mut taken: BTreeSet<String> = model.loads().keys().cloned().collect();
    let mut transferred = Vec::new();
    let mut cloned_refs = Vec::new();

    for (orig_name, load) in existing_loads {
        let Some(orig_set) = load.set() else { continue };
        if !set_targets_any_patch(model, orig_set, patches, patch_faces) {
            continue;
        }
        // Choose matching bore face set if the load targets a specific bore face, else default exterior set.
        let mut target_set = default_ext_set;
        if let Some(set) = model.set(orig_set) {
            for (bore_name, ext_set_name) in bore_ext_sets {
                let hits_bore = set.geometry.iter().any(|g| matches!(&g.entity, Entity::Face(f) if f == bore_name));
                if hits_bore {
                    target_set = ext_set_name.as_str();
                    break;
                }
            }
        }
        if model.set(target_set).is_none_or(|s| s.faces.is_empty()) {
            warnings.push(format!("warning: host load `{orig_name}` targets a cut patch, but no exposed crack-block faces matched `{target_set}`"));
            continue;
        }
        match load {
            Load::HydrostaticPressure { .. } => {
                warnings.push(format!(
                    "warning: Load::HydrostaticPressure `{orig_name}` targets the cut cavity/bore patch and is not automatically cloned in Stage B2a"
                ));
            }
            Load::BearingLoad { .. } => {
                warnings.push(format!(
                    "warning: Load::BearingLoad `{orig_name}` targets the cut cavity/bore patch and is not automatically cloned in Stage B2a"
                ));
            }
            _ => {
                if let Some(cloned) = clone_load_for_set(&load, target_set) {
                    let new_name = unique_prefixed_name(prefix, "load", &orig_name, &taken);
                    taken.insert(new_name.clone());
                    let fp = load_fingerprint(&cloned);
                    model.add_load(&new_name, cloned)?;
                    attach_load_to_steps(model, &new_name, |st| st.loads.iter().any(|n| n == &orig_name))?;
                    transferred.push(new_name.clone());
                    cloned_refs.push(ClonedLoadRef { name: new_name, fingerprint: fp });
                }
            }
        }
    }
    Ok((transferred, cloned_refs))
}

/// Transfers coplanar symmetry `Displacement` and native `Symmetry` (Cartesian and inclined) BCs
/// onto matching crack-block exterior nodes (respecting B1 Puso–Laursen precedence: symmetry BCs
/// override mortar ties on shared nodes).
fn transfer_symmetry_bcs(model: &mut Model, prefix: &str, crack_node_labels: &[u32], char_len: f64) -> Result<Vec<String>> {
    let tol = 1.0e-5 * char_len.max(1.0e-6);
    let existing_bcs: Vec<(String, BoundaryCondition)> =
        model.boundary_conditions().iter().filter(|(n, _)| !prefix_matches(n, prefix)).map(|(n, bc)| (n.clone(), bc.clone())).collect();

    let mut taken_bcs: BTreeSet<String> = model.boundary_conditions().keys().cloned().collect();
    let mut taken_sets: BTreeSet<String> = model.sets().keys().cloned().collect();
    let mut created = Vec::new();

    for (orig_name, bc) in existing_bcs {
        let (set_name, plane_normal, cloned_bc_kind) = match bc {
            BoundaryCondition::Displacement { target: Target::Set(set_name), values } => {
                // Only transfer zero-valued single-axis translational symmetry Displacement BCs.
                let fixed_axes: Vec<usize> = (0..3).filter(|&k| values[k] == Some(0.0)).collect();
                let has_nonzero_or_rot = (0..3).any(|k| values[k].is_some_and(|v| v != 0.0)) || (3..6).any(|k| values[k].is_some());
                if fixed_axes.len() != 1 || has_nonzero_or_rot {
                    continue;
                }
                let mut normal = [0.0; 3];
                normal[fixed_axes[0]] = 1.0;
                (set_name, normal, BoundaryCondition::Displacement { target: Target::Set(String::new()), values })
            }
            BoundaryCondition::Symmetry { target: Target::Set(set_name), plane } => {
                let Some(normal) = plane.unit_normal() else { continue };
                (set_name, normal, BoundaryCondition::Symmetry { target: Target::Set(String::new()), plane })
            }
            _ => continue,
        };
        let Some(rset) = model.resolve_set_partial(&set_name) else {
            continue;
        };
        let signed_dist = |xyz: [f64; 3]| xyz[0] * plane_normal[0] + xyz[1] * plane_normal[1] + xyz[2] * plane_normal[2];
        let host_offsets: Vec<f64> =
            rset.nodes.iter().filter_map(|&nid| model.node(nid).map(|n| signed_dist(n.xyz))).filter(|d| d.is_finite()).collect();
        if host_offsets.is_empty() {
            continue;
        }
        let min_d = host_offsets.iter().copied().fold(f64::INFINITY, f64::min);
        let max_d = host_offsets.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !min_d.is_finite() || !max_d.is_finite() || (max_d - min_d).abs() > tol {
            continue;
        }
        let plane_d = 0.5 * (min_d + max_d);
        let mut matched_nodes: Vec<u32> = crack_node_labels
            .iter()
            .copied()
            .filter(|&nid| {
                model.node(nid).is_some_and(|n| {
                    let d = signed_dist(n.xyz);
                    d.is_finite() && (d - plane_d).abs() <= tol
                })
            })
            .collect();
        matched_nodes.sort_unstable();
        matched_nodes.dedup();
        if matched_nodes.is_empty() {
            continue;
        }
        let bc_set_name = unique_prefixed_name(prefix, "sym_nodes", &orig_name, &taken_sets);
        taken_sets.insert(bc_set_name.clone());
        model.add_set(&bc_set_name, Set { nodes: matched_nodes, ..Set::default() })?;

        let new_bc_name = unique_prefixed_name(prefix, "sym", &orig_name, &taken_bcs);
        taken_bcs.insert(new_bc_name.clone());
        let cloned_bc = match cloned_bc_kind {
            BoundaryCondition::Displacement { values, .. } => BoundaryCondition::Displacement { target: Target::Set(bc_set_name), values },
            BoundaryCondition::Symmetry { plane, .. } => BoundaryCondition::Symmetry { target: Target::Set(bc_set_name), plane },
            _ => continue,
        };
        model.add_boundary_condition(&new_bc_name, cloned_bc)?;
        attach_bc_to_steps(model, &new_bc_name, |st| st.boundary_conditions.iter().any(|n| n == &orig_name))?;
        created.push(new_bc_name);
    }
    Ok(created)
}

fn front_end_grazing_angle_lt_deg(
    constructor: ConstructorKind,
    a: f64,
    c: f64,
    point: [f64; 3],
    crack_plane_normal: [f64; 3],
    anchor_tangent: [f64; 3],
    anchor_surface_normal: Option<[f64; 3]>,
    bore_specs: &[BoreSurfaceSpec],
    r_tube_used: f64,
    limit_deg: f64,
) -> bool {
    use fieldcraft_mesh::crack::CrackFrontCurve;
    let check_curve = |curve: &dyn CrackFrontCurve| -> bool {
        let len = curve.arc_length();
        let near_tol = r_tube_used.max(0.01 * a.min(c)).max(1.0e-6);
        for s_end in [0.0, len] {
            let p_end = curve.eval(s_end);
            let Some(t_end) = unit3(curve.tangent(s_end)) else { continue };
            for bore in bore_specs {
                let Some(proj) = bore.surface.project(p_end) else { continue };
                let dist = norm3([p_end[0] - proj[0], p_end[1] - proj[1], p_end[2] - proj[2]]);
                if dist <= near_tol
                    && let Some(n_free) = bore.surface.normal_at(proj).and_then(unit3)
                {
                    let grazing_deg = dot3(t_end, n_free).abs().clamp(0.0, 1.0).asin().to_degrees();
                    if grazing_deg < limit_deg {
                        return true;
                    }
                }
            }
            if bore_specs.is_empty()
                && let Some(n_free) = anchor_surface_normal
            {
                let grazing_deg = dot3(t_end, n_free).abs().clamp(0.0, 1.0).asin().to_degrees();
                if grazing_deg < limit_deg {
                    return true;
                }
            }
        }
        false
    };
    match constructor {
        ConstructorKind::SemiEllipticalSurface => {
            semi_elliptical_surface(a, c, point, crack_plane_normal, anchor_tangent).is_ok_and(|cv| check_curve(&cv))
        }
        ConstructorKind::QuarterEllipticalCorner => {
            quarter_elliptical_corner(a, c, point, crack_plane_normal, anchor_tangent).is_ok_and(|cv| check_curve(&cv))
        }
        ConstructorKind::EmbeddedElliptical | ConstructorKind::ThroughWall => false,
    }
}

struct BiarcFrontCurve {
    origin: [f64; 3],
    u: [f64; 3],
    v: [f64; 3],
    normal: [f64; 3],
    biarcs: Vec<BiarcSeg2>,
    total_len: f64,
    closed: bool,
}

impl BiarcFrontCurve {
    fn from_record(rec: &CrackCavityRecord) -> Result<Self> {
        if rec.biarcs.is_empty() {
            return Err(EngineError::invalid("prefix", "curve_validation: crack cavity has no biarc segments"));
        }
        let s0 = rec.biarcs.first().map_or(0.0, BiarcSeg2::s0);
        let s1 = rec.biarcs.last().map_or(0.0, BiarcSeg2::s1);
        let total_len = s1 - s0;
        if !total_len.is_finite() || total_len <= 0.0 {
            return Err(EngineError::invalid("prefix", "curve_validation: crack cavity biarc arc length must be positive"));
        }
        let closed = matches!(rec.curve_input, fieldcraft_model::CrackCurveInput::Points { closed: true, .. })
            || matches!(
                &rec.curve_input,
                fieldcraft_model::CrackCurveInput::Constructor { curve_kind, .. }
                    if matches!(curve_kind.as_str(), "embedded_elliptical" | "embedded_ellipse")
            );
        Ok(Self { origin: rec.plane_origin, u: rec.plane_u, v: rec.plane_v, normal: rec.plane_normal, biarcs: rec.biarcs.clone(), total_len, closed })
    }

    fn lift(&self, p2: [f64; 2]) -> [f64; 3] {
        [
            self.origin[0] + p2[0] * self.u[0] + p2[1] * self.v[0],
            self.origin[1] + p2[0] * self.u[1] + p2[1] * self.v[1],
            self.origin[2] + p2[0] * self.u[2] + p2[1] * self.v[2],
        ]
    }

    fn lift_dir(&self, d2: [f64; 2]) -> [f64; 3] {
        let d3 = [d2[0] * self.u[0] + d2[1] * self.v[0], d2[0] * self.u[1] + d2[1] * self.v[1], d2[0] * self.u[2] + d2[1] * self.v[2]];
        unit3(d3).unwrap_or(self.u)
    }

    fn segment_at(&self, s: f64) -> Option<(&BiarcSeg2, f64)> {
        let first = self.biarcs.first()?;
        let last = self.biarcs.last()?;
        let sq = first.s0() + s.clamp(0.0, self.total_len);
        for seg in &self.biarcs {
            if sq <= seg.s1() {
                let span = (seg.s1() - seg.s0()).max(1.0e-30);
                return Some((seg, ((sq - seg.s0()) / span).clamp(0.0, 1.0)));
            }
        }
        Some((last, 1.0))
    }
}

impl CrackFrontCurve for BiarcFrontCurve {
    fn eval(&self, s: f64) -> [f64; 3] {
        let Some((seg, f)) = self.segment_at(s) else {
            return self.origin;
        };
        let p2 = match *seg {
            BiarcSeg2::Line { start, end, .. } => [start[0] + f * (end[0] - start[0]), start[1] + f * (end[1] - start[1])],
            BiarcSeg2::Arc { start, center, sweep_rad, .. } => {
                let ang = f * sweep_rad;
                let (sn, cs) = ang.sin_cos();
                let rx = start[0] - center[0];
                let ry = start[1] - center[1];
                [center[0] + rx * cs - ry * sn, center[1] + rx * sn + ry * cs]
            }
        };
        self.lift(p2)
    }

    fn tangent(&self, s: f64) -> [f64; 3] {
        let Some((seg, f)) = self.segment_at(s) else {
            return self.u;
        };
        let d2 = match *seg {
            BiarcSeg2::Line { start, end, .. } => [end[0] - start[0], end[1] - start[1]],
            BiarcSeg2::Arc { start, center, sweep_rad, .. } => {
                let ang = f * sweep_rad;
                let (sn, cs) = ang.sin_cos();
                let rx = start[0] - center[0];
                let ry = start[1] - center[1];
                let vx = rx * cs - ry * sn;
                let vy = rx * sn + ry * cs;
                let sign = if sweep_rad >= 0.0 { 1.0 } else { -1.0 };
                [-vy * sign, vx * sign]
            }
        };
        self.lift_dir(d2)
    }

    fn surface_normal(&self, _s: f64) -> Option<[f64; 3]> {
        Some(self.normal)
    }

    fn arc_length(&self) -> f64 {
        self.total_len
    }

    fn is_closed(&self) -> bool {
        self.closed
    }
}

/// Computes the available dual-buffer radial distance `d_buf = r_box - r_halo` for a cavity
/// crack block given the core ring schedule and default halo ring count.
///
/// `extract_hex_halo` extracts `max_ring + 1` rings outside the crack front:
/// - For the default elastic halo (`DEFAULT_ELASTIC_DOMAIN_RINGS.1 = 4`), `halo_rings = 5`.
/// - When `n_rings + MIN_TRANSITION_RINGS >= DEFAULT_EPFM_DOMAIN_RINGS.1 + 3` (13),
///   `resolve_max_ring` can auto-promote nonlinear steps to `DEFAULT_EPFM_DOMAIN_RINGS.1` (10),
///   so `halo_rings = 11` gives the conservative EPFM-promoted bound.
fn compute_actual_d_buf(r_start: f64, r_box: f64, n_rings: usize, ring_grading: f64) -> f64 {
    let r_core = MAX_CORE_TO_BOX_RATIO * r_box;
    let radii = compute_ring_radii(r_start, r_core, n_rings, ring_grading);
    let halo_rings = if n_rings.saturating_add(MIN_TRANSITION_RINGS) >= DEFAULT_EPFM_DOMAIN_RINGS.1 + 3 {
        DEFAULT_EPFM_DOMAIN_RINGS.1 + 1
    } else {
        DEFAULT_ELASTIC_DOMAIN_RINGS.1 + 1
    };
    let r_halo = if halo_rings <= n_rings {
        radii.get(halo_rings).copied().unwrap_or(r_core)
    } else {
        let trans_frac = ((halo_rings - n_rings) as f64 / MIN_TRANSITION_RINGS as f64).min(1.0);
        r_core + trans_frac * (r_box - r_core)
    };
    (r_box - r_halo).max(0.0)
}

fn check_cavity_dual_buffer(prefix: &str, r_start: f64, r_box: f64, n_rings: usize, ring_grading: f64, h_host: f64) -> Result<Option<String>> {
    let default_elastic_halo_rings = DEFAULT_ELASTIC_DOMAIN_RINGS.1 + 1;
    if n_rings >= default_elastic_halo_rings {
        let actual_d_buf = compute_actual_d_buf(r_start, r_box, n_rings, ring_grading);
        if actual_d_buf < h_host {
            return Err(EngineError::invalid(
                "prefix",
                format!(
                    "cavity_dual_buffer: crack cavity `{prefix}` has d_buf ({actual_d_buf:.3e} m) < h_host ({h_host:.3e} m) for n_rings={n_rings}; increase `r_box` or refine the host mesh",
                ),
            ));
        }
        Ok(None)
    } else {
        let r_core = MAX_CORE_TO_BOX_RATIO * r_box;
        let trans_d_buf = (r_box - r_core).max(0.0);
        if trans_d_buf < h_host {
            return Err(EngineError::invalid(
                "prefix",
                format!(
                    "cavity_dual_buffer: crack cavity `{prefix}` has transition d_buf ({trans_d_buf:.3e} m) < h_host ({h_host:.3e} m) for n_rings={n_rings}; increase `r_box` or refine the host mesh",
                ),
            ));
        }
        Ok(Some(format!(
            "crack block `{prefix}` has n_rings={n_rings} (< {default_elastic_halo_rings}), which leaves < 2 buffer rings for the default elastic halo (max_ring={}); pass explicit `rings <= {}` on the crack front or increase `n_rings >= {default_elastic_halo_rings}`",
            DEFAULT_ELASTIC_DOMAIN_RINGS.1,
            n_rings.saturating_sub(1),
        )))
    }
}

fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    let cavity = p.get("prefix").and_then(Value::as_str).map(str::trim).filter(|x| !x.is_empty()).and_then(|pfx| s.model.crack_cavity(pfx).cloned());
    let cavity_eps_slit = cavity.as_ref().map(|cav| cav.eps_slit);
    let args = parse_args(p, cavity.as_ref())?;
    let prefix = args.prefix.clone();

    // Check prefix collision before doing work (deferring mutation until mesh generation succeeds).
    if !args.replace && has_existing_prefix_entities(&s.model, &prefix) {
        return Err(EngineError::Params(format!("crack block prefix `{prefix}` already exists; choose another prefix or pass `replace: true`")));
    }

    // Resolve optional pre-cut smooth analytic cavity wall & 0–2 intersecting bore faces (mm -> SI m).
    let mut cavity_face_name = args.body.clone().unwrap_or_else(|| "standalone".into());
    let mut cavity_face_names: Vec<String> = Vec::new();
    let mut cavity_fingerprint = None;
    let mut cavity_surface: Option<AnalyticSurface> = None;
    let mut cavity_box: Option<CavityBoxSpec> = None;
    let mut host_cavity_faces: Vec<ElementFace> = Vec::new();
    let mut host_wake_faces: Vec<ElementFace> = Vec::new();
    let mut host_cavity_edge_size: Option<f64> = None;
    let mut patch_refs: Vec<(String, String)> = Vec::new();
    let mut patch_faces: BTreeSet<ElementFace> = BTreeSet::new();
    let mut warnings: Vec<String> = Vec::new();

    let (anchor_tangent, crack_plane_normal, anchor_surface_normal) = if let Some(cav) = &cavity {
        // 1. Validate record and verify cavity_fingerprint freshness first.
        cav.validate().map_err(|e| EngineError::invalid("prefix", format!("cavity_fingerprint: {e}")))?;
        if let Some(design) = &s.design {
            let report = design.cavity_cuts.iter().find(|r| r.prefix == prefix).ok_or_else(|| {
                EngineError::invalid(
                    "prefix",
                    format!("cavity_fingerprint: crack cavity `{prefix}` is missing from the open design; re-run `geometry.crack_cavity` with `replace: true`"),
                )
            })?;
            let vol_scale = report.fingerprint.volume_delta.abs().max(cav.fingerprint.volume_delta.abs()).max(1.0e-30);
            let fp_matches = report.fingerprint.cavity_face_count == cav.fingerprint.cavity_face_count
                && report.fingerprint.wake_face_count == cav.fingerprint.wake_face_count
                && report.fingerprint.surface_checksum == cav.fingerprint.surface_checksum
                && (report.fingerprint.volume_delta - cav.fingerprint.volume_delta).abs() <= 1.0e-12 * vol_scale;
            if !fp_matches {
                return Err(EngineError::invalid(
                    "prefix",
                    format!(
                        "cavity_fingerprint: crack cavity `{prefix}` is stale relative to the open design; re-run `geometry.crack_cavity` with `replace: true`"
                    ),
                ));
            }
            // Resolve `crack_cavity:<prefix>*` faces from the host body.
            let body = design.body(&cav.host_body).ok_or_else(|| {
                EngineError::invalid("prefix", format!("host_surface_check: host body `{}` not found in the open design", cav.host_body))
            })?;
            cavity_face_names = body.faces().iter().map(|f| f.name.clone()).filter(|name| matches_cavity_face(name, &prefix)).collect();
            cavity_face_names.sort();
            cavity_face_names.dedup();
            if cavity_face_names.is_empty() {
                return Err(EngineError::invalid(
                    "prefix",
                    format!("cavity_face_naming: no faces matching `crack_cavity:{prefix}*` found on host body `{}`", cav.host_body),
                ));
            }
            let mut wake_face_names: Vec<String> =
                body.faces().iter().map(|f| f.name.clone()).filter(|name| matches_wake_face(name, &prefix)).collect();
            wake_face_names.sort();
            wake_face_names.dedup();
            for fname in &wake_face_names {
                host_wake_faces.extend(host_faces_for_geometry_face(&s.model, &cav.host_body, fname));
            }
            host_wake_faces.sort();
            host_wake_faces.dedup();
        } else {
            // Headless mesh-only model without an open design: derive face names from descriptors.
            cavity_face_names = cav.wall_descriptors.iter().map(|w| w.face_label.clone()).collect();
            cavity_face_names.sort();
            cavity_face_names.dedup();
            warnings.push(format!(
                "warning: crack cavity `{prefix}` has no open design; host wake faces matching `crack_wake_{{pos,neg}}:{prefix}*` were not auto-collected"
            ));
        }
        cavity_face_name = cavity_face_names.first().cloned().unwrap_or_else(|| format!("crack_cavity:{prefix}"));
        cavity_fingerprint = Some(cav.fingerprint);
        for fname in &cavity_face_names {
            let faces = host_faces_for_geometry_face(&s.model, &cav.host_body, fname);
            host_cavity_faces.extend(faces.iter().copied());
            patch_refs.push((cav.host_body.clone(), fname.clone()));
            patch_faces.extend(faces);
        }
        host_cavity_faces.sort();
        host_cavity_faces.dedup();
        host_cavity_edge_size = minimum_face_edge_length(&s.model, &host_cavity_faces);

        // 2. Enforce dual-buffer invariant d_buf >= h_host before meshing using the actual ring
        //    schedule from `args.n_rings` (not the cut-time estimate in `cav.d_buf`).
        if let Some(h_host) = host_cavity_edge_size {
            let r_start = args.tip_mode.keyhole_radius().unwrap_or(0.0);
            if let Some(warn) = check_cavity_dual_buffer(&prefix, r_start, cav.r_box, args.n_rings, args.ring_grading, h_host)? {
                warnings.push(warn);
            }
        }

        // 3. Validate full-box sector split & combined <= 50_000 element budget.
        full_box_sector_split(args.n_sectors).map_err(|e| EngineError::invalid("n_sectors", e.to_string()))?;
        let n_r_total = args.n_rings.saturating_add(MIN_TRANSITION_RINGS);
        let est = estimate_crack_block_elements(n_r_total, args.n_sectors, args.n_phi).map_err(|e| EngineError::Params(e.to_string()))?;
        let combined = s.model.elements().len().saturating_add(est);
        if combined > MAX_CRACK_ELEMENTS_WASM {
            return Err(EngineError::Params(format!(
                "cavity crack block `{prefix}` combined element count ({combined}) exceeds budget {MAX_CRACK_ELEMENTS_WASM} (host={}, block≈{est})",
                s.model.elements().len()
            )));
        }

        cavity_box = Some(CavityBoxSpec {
            wall_descriptors: cav.wall_descriptors.clone(),
            biarcs: cav.biarcs.clone(),
            r_box: cav.r_box,
            r_core: MAX_CORE_TO_BOX_RATIO * cav.r_box,
            n_trans: MIN_TRANSITION_RINGS,
            eps_slit: cav.eps_slit,
        });
        (cav.plane_u, cav.plane_normal, Some(cav.plane_normal))
    } else {
        // Stage B2a standalone / single-face analytic cavity mode (unchanged).
        let (anchor_tangent, crack_plane_normal, anchor_surface_normal) = derive_anchor_frame(s, &args)?;
        if let Some(cf) = &args.cavity_face {
            let body = args.body.as_deref().ok_or_else(|| EngineError::invalid("body", "is required when `cavity_face` is specified"))?;
            let (_, resolved_name, surf) = resolve_body_face(s, body, cf)?;
            let analytic =
                surf.ok_or_else(|| EngineError::Params(format!("cavity face `{resolved_name}` on body `{body}` has no analytic FaceSurface")))?;
            cavity_face_name = resolved_name.clone();
            cavity_surface = Some(analytic);
            host_cavity_faces = host_faces_for_geometry_face(&s.model, body, &resolved_name);
            host_cavity_edge_size = minimum_face_edge_length(&s.model, &host_cavity_faces);
            patch_refs.push((body.to_string(), resolved_name));
            patch_faces.extend(host_cavity_faces.iter().copied());
        }
        (anchor_tangent, crack_plane_normal, anchor_surface_normal)
    };

    let mut bore_specs: Vec<BoreSurfaceSpec> = Vec::with_capacity(args.bore_faces.len());
    for bf in &args.bore_faces {
        let body = args.body.as_deref().ok_or_else(|| EngineError::invalid("body", "is required when `bore_faces` is specified"))?;
        let (_, resolved_name, surf) = resolve_body_face(s, body, bf)?;
        let analytic =
            surf.ok_or_else(|| EngineError::Params(format!("bore face `{resolved_name}` on body `{body}` has no analytic FaceSurface")))?;
        let bf_host_faces = host_faces_for_geometry_face(&s.model, body, &resolved_name);
        patch_refs.push((body.to_string(), resolved_name.clone()));
        patch_faces.extend(bf_host_faces.iter().copied());
        bore_specs.push(BoreSurfaceSpec { name: resolved_name, surface: analytic });
    }

    // Pre-allocation element cap check.
    let est = estimate_crack_block_elements(args.n_rings.saturating_add(cavity_box.as_ref().map_or(0, |b| b.n_trans)), args.n_sectors, args.n_phi)
        .map_err(|e| EngineError::Params(e.to_string()))?;
    let cap = max_crack_elements().min(s.limits.max_import_elements);
    if est > cap {
        return Err(EngineError::Params(format!("crack block `{prefix}` requires ~{est} elements, exceeding session limit {cap}")));
    }

    let default_r_tube = cavity.as_ref().map_or_else(|| (0.05 * args.a.min(args.t.unwrap_or(args.a))).max(1.0e-5), |cav| cav.r_box);
    let r_tube = args.r_tube.unwrap_or(default_r_tube);
    let has_cavity = cavity_surface.is_some() || cavity_box.is_some();
    let params = CrackBlockParams {
        prefix: prefix.clone(),
        crack_plane_normal,
        tip_mode: args.tip_mode,
        r_tube,
        n_rings: args.n_rings,
        ring_grading: args.ring_grading,
        n_sectors: args.n_sectors,
        n_phi: args.n_phi,
        phi_clustering: args.phi_clustering,
        core_rings: 2,
        halo_rings: 2,
        host_cavity_edge_size,
        cavity_surface,
        cavity_box,
        bore_faces: bore_specs.clone(),
    };

    let c_val = args.c.unwrap_or(args.a);
    let mesh = if let Some(cav) = &cavity {
        let curve = BiarcFrontCurve::from_record(cav)?;
        generate_crack_block(&curve, &params).map_err(|e| EngineError::Params(e.to_string()))?
    } else {
        match args.constructor {
            ConstructorKind::SemiEllipticalSurface => {
                let curve = semi_elliptical_surface(args.a, c_val, args.point, crack_plane_normal, anchor_tangent)
                    .map_err(|e| EngineError::Params(e.to_string()))?;
                generate_crack_block(&curve, &params).map_err(|e| EngineError::Params(e.to_string()))?
            }
            ConstructorKind::QuarterEllipticalCorner => {
                let curve = quarter_elliptical_corner(args.a, c_val, args.point, crack_plane_normal, anchor_tangent)
                    .map_err(|e| EngineError::Params(e.to_string()))?;
                generate_crack_block(&curve, &params).map_err(|e| EngineError::Params(e.to_string()))?
            }
            ConstructorKind::EmbeddedElliptical => {
                let curve = embedded_elliptical(args.a, c_val, args.point, crack_plane_normal, anchor_tangent)
                    .map_err(|e| EngineError::Params(e.to_string()))?;
                generate_crack_block(&curve, &params).map_err(|e| EngineError::Params(e.to_string()))?
            }
            ConstructorKind::ThroughWall => {
                let thickness = args.t.unwrap_or(args.a);
                let curve =
                    through_wall(thickness, args.point, crack_plane_normal, anchor_tangent).map_err(|e| EngineError::Params(e.to_string()))?;
                generate_crack_block(&curve, &params).map_err(|e| EngineError::Params(e.to_string()))?
            }
        }
    };

    // Re-check combined element budget after generate_crack_block() because
    // merge_biarc_knot_stations() can insert axial stations beyond args.n_phi.
    if has_cavity {
        check_combined_budget(&prefix, s.model.elements().len(), mesh.elements.len(), MAX_CRACK_ELEMENTS_WASM)?;
    }

    // Enforce Doc B2 §5 / B2.1 normal-gap failure gate when a smooth analytic cavity wall is bound.
    if has_cavity && (!mesh.diagnostics.max_normal_gap_over_h.is_finite() || mesh.diagnostics.max_normal_gap_over_h > MAX_NORMAL_GAP_OVER_H) {
        return Err(EngineError::Params(format!(
            "crack block `{prefix}` failed cavity tie gap gate: max_normal_gap_over_h ({:.3e}) > {:.3e}",
            mesh.diagnostics.max_normal_gap_over_h, MAX_NORMAL_GAP_OVER_H
        )));
    }

    // Clone model so any error leaves Session untouched.
    let mut model = s.model.clone();
    let replaced = if args.replace { cleanup_prefix(&mut model, &prefix, &mut warnings)? } else { false };

    let (node_base, elem_base) = super::fresh_labels(&model, mesh.points.len(), mesh.elements.len())?;
    let mut crack_node_labels = Vec::with_capacity(mesh.points.len());
    for (idx, &xyz) in mesh.points.iter().enumerate() {
        let label = node_base + (idx as u32);
        model.set_node(label, xyz)?;
        crack_node_labels.push(label);
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        let label = elem_base + (idx as u32);
        let nodes: Vec<u32> = conn.iter().map(|&nid| node_base + nid).collect();
        model.set_element(label, ElementKind::Hex20, nodes)?;
    }

    // Install caller-prefixed sets deterministically.
    let mut all_sets: BTreeMap<String, Set> = BTreeMap::new();
    for (name, nodes) in &mesh.sets.node_sets {
        all_sets.entry(name.clone()).or_default().nodes = nodes.iter().map(|&id| node_base + id).collect();
    }
    for (name, elems) in &mesh.sets.element_sets {
        all_sets.entry(name.clone()).or_default().elements = elems.iter().map(|&id| elem_base + id).collect();
    }
    for (name, faces) in &mesh.sets.face_sets {
        all_sets.entry(name.clone()).or_default().faces = faces.iter().map(|&(eid, face)| ElementFace { element: elem_base + eid, face }).collect();
    }

    let tie_faces_key = format!("{prefix}_cavity_tie_faces");
    let exterior_faces_key = format!("{prefix}_exterior_faces");
    let mut ext_faces: Vec<ElementFace> = Vec::new();
    let mut bore_ext_sets: Vec<(String, String)> = Vec::new();
    let h_ref = host_cavity_edge_size.unwrap_or_else(|| mesh.r_tube_used / (args.n_rings as f64));
    for (bi, bore) in bore_specs.iter().enumerate() {
        let matched = crack_block_faces_on_surface(&mesh.points, &mesh.elements, elem_base, &bore.surface, 0.25 * h_ref.max(1.0e-6));
        if !matched.is_empty() {
            let bkey = format!("{prefix}_bore_{bi}_faces");
            ext_faces.extend(matched.iter().copied());
            all_sets.entry(bkey.clone()).or_default().faces = matched;
            bore_ext_sets.push((bore.name.clone(), bkey));
        }
    }
    if ext_faces.is_empty()
        && let Some(tie_set) = all_sets.get(&tie_faces_key)
    {
        ext_faces.extend(tie_set.faces.iter().copied());
    }
    ext_faces.sort();
    ext_faces.dedup();
    all_sets.entry(exterior_faces_key.clone()).or_default().faces = ext_faces;

    let mut sets_summary = Vec::with_capacity(all_sets.len());
    for (name, set) in all_sets {
        let entry = json!({"name": name, "nodes": set.nodes.len(), "elements": set.elements.len(), "faces": set.faces.len()});
        model.add_set(&name, set)?;
        sets_summary.push(entry);
    }

    // Create explicit mortar tie when cavity face has host mesh faces.
    let mut ties_created = Vec::new();
    if has_cavity {
        let main_set_name = format!("{prefix}_cavity_tie_main");
        let sec_set_name = format!("{prefix}_cavity_tie_secondary");
        let tie_name = format!("{prefix}_cavity_tie");
        if !host_cavity_faces.is_empty() {
            let tie_sec_faces = model.set(&tie_faces_key).map(|s| s.faces.clone()).unwrap_or_default();
            if !tie_sec_faces.is_empty() {
                // In cavity-box mode, tiny sliver faces on the outer tie skin or host cavity must
                // not collapse `DEFAULT_TIE_TOL_FRACTION * h_min` below the curved-face gap, and
                // auto-computed tolerance must stay strictly below `0.4 * eps_slit` so mortar ties
                // never bridge across the `2 * eps_slit` wake slit.
                let explicit_tol =
                    cavity_tie_position_tolerance(args.position_tolerance, &model, &tie_sec_faces, host_cavity_edge_size, h_ref, cavity_eps_slit);
                model.add_set(&main_set_name, Set { faces: host_cavity_faces.clone(), ..Set::default() })?;
                model.add_set(&sec_set_name, Set { faces: tie_sec_faces, ..Set::default() })?;
                model.add_tie(&tie_name, Tie { main: main_set_name, secondary: sec_set_name, position_tolerance: Some(explicit_tol) })?;
                ties_created.push(tie_name);
            }
        } else {
            warnings.push(format!("warning: cavity face `{cavity_face_name}` has no tagged host mesh faces yet; tie `{tie_name}` was skipped"));
        }
    }

    // Transfer supported host face loads and coplanar symmetry Displacement BCs.
    let (transferred_loads, cloned_load_refs) =
        transfer_host_loads(&mut model, &prefix, &patch_refs, &patch_faces, &exterior_faces_key, &bore_ext_sets, &mut warnings)?;
    let transferred_bcs = transfer_symmetry_bcs(&mut model, &prefix, &crack_node_labels, mesh.r_tube_used)?;

    // Optional face-only host wake-face set for cavity-bound crack blocks.
    // Keep `<prefix>_crack_face` pure Hex20 so `cleanup_prefix` never deletes host Tet10 elements
    // and `infer_advance_hints` is untouched.
    let wake_face_set_name = format!("{prefix}_wake_face");
    if !host_wake_faces.is_empty() {
        model.add_set(&wake_face_set_name, Set { faces: host_wake_faces.clone(), ..Set::default() })?;
    }

    // Optional crack-face pressure load on `<prefix>_crack_face` (or `<prefix>_crack_face_loaded`
    // union with host wake slit faces when cavity-bound).
    let crack_face_load = if let Some(press) = args.crack_face_pressure {
        let cf_set = format!("{prefix}_crack_face");
        let load_set = if !host_wake_faces.is_empty() {
            let loaded_set_name = format!("{prefix}_crack_face_loaded");
            let mut union_faces = model.set(&cf_set).map(|st| st.faces.clone()).unwrap_or_default();
            union_faces.extend(host_wake_faces.iter().copied());
            union_faces.sort();
            union_faces.dedup();
            model.add_set(&loaded_set_name, Set { faces: union_faces, ..Set::default() })?;
            loaded_set_name
        } else {
            cf_set
        };
        let load_name = format!("{prefix}_crack_face_pressure");
        model.add_load(&load_name, Load::Pressure { set: load_set, magnitude: press })?;
        attach_load_to_steps(&mut model, &load_name, |st| {
            matches!(st.procedure, Procedure::Static {} | Procedure::NonlinearStatic(_) | Procedure::CoupledTemperatureDisplacement {})
        })?;
        Some(load_name)
    } else {
        None
    };

    // Persist durable CrackBlockRecord metadata (FORMAT_VERSION = 7 compatible).
    let host_body = cavity.as_ref().map_or_else(|| args.body.clone().unwrap_or_else(|| "standalone".into()), |c| c.host_body.clone());
    model.add_crack_block(CrackBlockRecord {
        prefix: prefix.clone(),
        host_body,
        tip_mode: args.tip_mode,
        cavity_face: cavity_face_name,
        cavity_faces: cavity_face_names,
        cavity_fingerprint,
        cloned_loads: cloned_load_refs,
    })?;

    // Advisories (Doc B2 §5).
    let api579_a_over_t_gt_0_8 = args.t.is_some_and(|t| args.a / t > 0.8);
    let corner_singularity_phi_lt_5deg = match args.constructor {
        ConstructorKind::SemiEllipticalSurface | ConstructorKind::QuarterEllipticalCorner => front_end_grazing_angle_lt_deg(
            args.constructor,
            args.a,
            c_val,
            args.point,
            crack_plane_normal,
            anchor_tangent,
            anchor_surface_normal,
            &bore_specs,
            mesh.r_tube_used,
            CORNER_SINGULARITY_DEG,
        ),
        ConstructorKind::EmbeddedElliptical | ConstructorKind::ThroughWall => false,
    };
    let opposite_wall_breakthrough = mesh.diagnostics.opposite_wall_breakthrough;
    let non_planar_crack_surface_unsupported = !mesh.diagnostics.used_bishop_fallback || mesh.diagnostics.max_twist_deg > 1.0e-6;

    s.model = model;

    let length_unit = s.units().symbol(Quantity::Length).to_string();
    Ok(json!({
        "prefix": prefix,
        "replaced": replaced,
        "nodes": mesh.points.len(),
        "elements": mesh.elements.len(),
        "sets": sets_summary,
        "ties": ties_created,
        "bcs": transferred_bcs,
        "crack_face_load": crack_face_load,
        "wake_face_count": host_wake_faces.len(),
        "tip_mode": tip_mode_str(args.tip_mode),
        "integration": args.integration,
        "r_tube_used": mesh.r_tube_used,
        "length_unit": length_unit,
        "min_jacobian_ratio": mesh.diagnostics.min_jacobian_ratio,
        "collapsed_wedge_multiplicity": mesh.diagnostics.collapsed_wedge_multiplicity,
        "curvature_clamped": mesh.diagnostics.curvature_clamped,
        "max_kappa_r": mesh.diagnostics.max_kappa_r,
        "max_twist_deg": mesh.diagnostics.max_twist_deg,
        "used_bishop_fallback": mesh.diagnostics.used_bishop_fallback,
        "cavity_straightened": mesh.diagnostics.cavity_straightened,
        "max_normal_gap_over_h": mesh.diagnostics.max_normal_gap_over_h,
        "max_chord_separation_over_h": mesh.diagnostics.max_chord_separation_over_h,
        "min_ring_distance_to_tie": mesh.diagnostics.min_ring_distance_to_tie,
        "transferred_loads": transferred_loads,
        "api579_a_over_t_gt_0_8": api579_a_over_t_gt_0_8,
        "corner_singularity_phi_lt_5deg": corner_singularity_phi_lt_5deg,
        "opposite_wall_breakthrough": opposite_wall_breakthrough,
        "non_planar_crack_surface_unsupported": non_planar_crack_surface_unsupported,
        "warnings": warnings,
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use fieldcraft_model::{BoundaryCondition, NonlinearStatic, Step, Target};

    fn base_params(prefix: &str) -> Value {
        json!({
            "prefix": prefix,
            "point": [0.0, 0.0, 0.0],
            "tangent": [1.0, 0.0, 0.0],
            "crack_normal": [0.0, 1.0, 0.0],
            "constructor": "semi_elliptical_surface",
            "dimensions": {"a": 10.0, "c": 20.0, "t": 25.0},
            "tip_mode": "collapsed_quarter_point",
            "n_rings": 4,
            "n_sectors": 6,
            "n_phi": 20,
            "crack_face_pressure": 15.0,
        })
    }

    #[test]
    fn generates_prefixed_crack_block_with_all_doc_b2_keys_and_display_units() {
        let mut s = Session::default();
        s.execute("model.units", &json!({"system": "in-lbf-s-psi"})).unwrap();
        let params = json!({
            "prefix": "c1",
            "point": [0.0, 0.0, 0.0],
            "tangent": [1.0, 0.0, 0.0],
            "crack_normal": [0.0, 1.0, 0.0],
            "constructor": "semi_elliptical_surface",
            "dimensions": {"a": 0.9, "c": 1.2, "t": 1.0},
            "tip_mode": "collapsed_quarter_point",
            "n_rings": 4,
            "n_sectors": 6,
            "n_phi": 20,
            "crack_face_pressure": 100.0,
        });
        let res = s.execute("mesh.crack_block", &params).unwrap();
        assert_eq!(res["prefix"], "c1");
        assert_eq!(res["length_unit"], "in");
        assert_eq!(res["api579_a_over_t_gt_0_8"], true);
        assert!(res["nodes"].as_u64().unwrap() > 0);
        assert!(res["elements"].as_u64().unwrap() > 0);
        for key in [
            "min_jacobian_ratio",
            "collapsed_wedge_multiplicity",
            "curvature_clamped",
            "max_kappa_r",
            "max_twist_deg",
            "cavity_straightened",
            "max_normal_gap_over_h",
            "max_chord_separation_over_h",
            "min_ring_distance_to_tie",
            "transferred_loads",
            "api579_a_over_t_gt_0_8",
            "corner_singularity_phi_lt_5deg",
            "opposite_wall_breakthrough",
            "non_planar_crack_surface_unsupported",
        ] {
            assert!(res.get(key).is_some(), "missing Doc B2 §5 key `{key}` in {res}");
        }
        assert!(s.model.set("c1_front").is_some());
        assert!(s.model.set("c1_tip_tied").is_some());
        assert!(s.model.set("c1_ring_1").is_some());
        assert!(s.model.set("c1_crack_face").is_some());
        assert!(s.model.load("c1_crack_face_pressure").is_some());
        assert_eq!(s.model.crack_block("c1").map(|r| r.tip_mode), Some(TipMode::CollapsedQuarterPoint));
    }

    #[test]
    fn prefix_collision_refuses_and_replace_cleans_only_matching_prefix() {
        let mut s = Session::default();
        s.execute("mesh.crack_block", &base_params("c1")).unwrap();
        s.model.add_set("user_keep", Set { nodes: vec![1], ..Set::default() }).unwrap();

        // Collision refused when replace: false.
        let err = s.execute("mesh.crack_block", &base_params("c1")).unwrap_err();
        assert!(err.to_string().contains("c1"), "{err}");

        // Second block with different prefix stays untouched when replacing `c1`.
        s.execute("mesh.crack_block", &base_params("c2")).unwrap();
        let c2_nodes_before = s.model.set("c2_front").unwrap().nodes.clone();

        // Replace `c1` cleanly.
        let mut rep = base_params("c1");
        rep["replace"] = json!(true);
        let res = s.execute("mesh.crack_block", &rep).unwrap();
        assert_eq!(res["replaced"], true);
        assert!(s.model.set("user_keep").is_some());
        assert_eq!(s.model.set("c2_front").unwrap().nodes, c2_nodes_before);
    }

    #[test]
    fn replace_warns_when_cloned_load_was_user_edited() {
        let mut s = Session::default();
        s.execute("mesh.crack_block", &base_params("c1")).unwrap();
        // Inject a ClonedLoadRef fingerprint mismatch to simulate user edit on a cloned load.
        let fp_mismatch = ClonedLoadRef { name: "c1_crack_face_pressure".into(), fingerprint: "0000000000000000".into() };
        let mut rec = s.model.crack_block("c1").unwrap().clone();
        rec.cloned_loads.push(fp_mismatch);
        s.model.replace_crack_block(rec).unwrap();

        let mut warnings = Vec::new();
        let existed = cleanup_prefix(&mut s.model, "c1", &mut warnings).unwrap();
        assert!(existed);
        assert!(warnings.iter().any(|w| w.contains("modified since generation")), "{warnings:?}");
    }

    #[test]
    fn transfers_supported_face_loads_warns_on_unsupported_and_transfers_symmetry_bc() {
        let mut model = Model::default();
        // Create minimal host node + hex8 element tagged on face 1 of ("Nozzle", "Cavity").
        let coords =
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]];
        for (i, xyz) in coords.iter().enumerate() {
            model.set_node((i + 1) as u32, *xyz).unwrap();
        }
        model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let tag = model.geometry_tag(&GeometryRef::face("Nozzle", "Cavity").unwrap()).unwrap();
        model.tag_element_face(1, 1, tag).unwrap();

        let cavity_set = Set { geometry: vec![GeometryRef::face("Nozzle", "Cavity").unwrap()], ..Set::default() };
        model.add_set("host_cavity", cavity_set).unwrap();
        model.add_set("c1_ext", Set { faces: vec![ElementFace { element: 1, face: 1 }], ..Set::default() }).unwrap();

        model.add_load("p_in", Load::Pressure { set: "host_cavity".into(), magnitude: 1e6 }).unwrap();
        model.add_load("conv", Load::Convection { set: "host_cavity".into(), film: 500.0, sink: 300.0 }).unwrap();
        model.add_load("trac", Load::Traction { set: "host_cavity".into(), vector: [0.0, 1e5, 0.0] }).unwrap();
        model.add_load("flux", Load::SurfaceFlux { set: "host_cavity".into(), flux: 1000.0 }).unwrap();
        model.add_load("rad", Load::Radiation { set: "host_cavity".into(), emissivity: 0.8, ambient: 300.0 }).unwrap();
        model
            .add_load(
                "hydro",
                Load::HydrostaticPressure { set: "host_cavity".into(), density: 1000.0, level: 2.0, gravity: Some(9.81), up: Some([0.0, 0.0, 1.0]) },
            )
            .unwrap();
        model
            .add_load("bearing", Load::BearingLoad { set: "host_cavity".into(), origin: [0.0; 3], axis: [0.0, 0.0, 1.0], force: [100.0, 0.0, 0.0] })
            .unwrap();

        let patches = vec![("Nozzle".to_string(), "Cavity".to_string())];
        let mut warnings = Vec::new();
        let (names, refs) = transfer_host_loads(&mut model, "c1", &patches, &BTreeSet::new(), "c1_ext", &[], &mut warnings).unwrap();
        assert_eq!(names.len(), 5, "{names:?}");
        assert_eq!(refs.len(), 5);
        assert!(warnings.iter().any(|w| w.contains("HydrostaticPressure")), "{warnings:?}");
        assert!(warnings.iter().any(|w| w.contains("BearingLoad")), "{warnings:?}");

        // Coplanar symmetry Displacement BC on y = 0 transfers to nodes at y = 0.
        model.add_set("sym_y", Set { nodes: vec![1, 2, 3, 4], ..Set::default() }).unwrap();
        model
            .add_boundary_condition(
                "bc_sym_y",
                BoundaryCondition::Displacement { target: Target::Set("sym_y".into()), values: [None, Some(0.0), None, None, None, None] },
            )
            .unwrap();
        // Native Cartesian Symmetry BC on y = 0 and inclined Symmetry::Normal on x + y = 1.0.
        model
            .add_boundary_condition(
                "native_sym_y",
                BoundaryCondition::Symmetry { target: Target::Set("sym_y".into()), plane: fieldcraft_model::Symmetry::Y },
            )
            .unwrap();
        model.set_node(10, [1.0, 0.0, 0.0]).unwrap();
        model.set_node(11, [0.5, 0.5, 0.0]).unwrap();
        model.set_node(12, [0.0, 1.0, 0.0]).unwrap();
        model.add_set("sym_diag", Set { nodes: vec![10, 11], ..Set::default() }).unwrap();
        model
            .add_boundary_condition(
                "native_sym_diag",
                BoundaryCondition::Symmetry { target: Target::Set("sym_diag".into()), plane: fieldcraft_model::Symmetry::Normal([1.0, 1.0, 0.0]) },
            )
            .unwrap();
        let bcs = transfer_symmetry_bcs(&mut model, "c1", &[1, 2, 5, 6, 12], 1.0).unwrap();
        assert_eq!(bcs.len(), 3, "expected Displacement + Cartesian Symmetry + Normal Symmetry, got {bcs:?}");
        assert!(matches!(
            model.boundary_condition("c1_sym_native_sym_y"),
            Some(BoundaryCondition::Symmetry { plane: fieldcraft_model::Symmetry::Y, .. })
        ));
        assert!(matches!(
            model.boundary_condition("c1_sym_native_sym_diag"),
            Some(BoundaryCondition::Symmetry { target: Target::Set(s), plane: fieldcraft_model::Symmetry::Normal(_) })
                if model.set(s).is_some_and(|set| set.nodes == vec![2, 5, 12])
        ));
    }

    #[test]
    fn transfers_quarter_symmetric_ex911_symmetry_bcs() {
        let mut s = Session::default();
        // Host symmetry nodes lying on x = 0 and y = 0 (quarter-symmetric Ex 9.11 planes).
        s.model.set_node(9001, [0.0, 0.0, 0.0]).unwrap();
        s.model.set_node(9002, [0.0, 10.0, 0.0]).unwrap();
        s.model.set_node(9003, [10.0, 0.0, 0.0]).unwrap();
        s.model.add_set("host_sym_x", Set { nodes: vec![9001, 9002], ..Set::default() }).unwrap();
        s.model.add_set("host_sym_y", Set { nodes: vec![9001, 9003], ..Set::default() }).unwrap();
        s.model
            .add_boundary_condition(
                "sym_x",
                BoundaryCondition::Symmetry { target: Target::Set("host_sym_x".into()), plane: fieldcraft_model::Symmetry::X },
            )
            .unwrap();
        s.model
            .add_boundary_condition(
                "sym_y",
                BoundaryCondition::Symmetry { target: Target::Set("host_sym_y".into()), plane: fieldcraft_model::Symmetry::Y },
            )
            .unwrap();
        let mut step = fieldcraft_model::Step::new("Load", Procedure::Static {});
        step.boundary_conditions.insert("sym_x".into());
        step.boundary_conditions.insert("sym_y".into());
        s.model.add_step(step, None).unwrap();

        let reply = s
            .execute(
                "mesh.crack_block",
                &json!({
                    "prefix": "ex911",
                    "point": [0.0, 0.0, 0.0],
                    "tangent": [1.0, 0.0, 0.0],
                    "crack_normal": [0.0, 1.0, 0.0],
                    "constructor": "quarter_elliptical_corner",
                    "dimensions": {"a": 10.0, "c": 20.0},
                    "n_rings": 3,
                    "n_sectors": 8,
                    "n_phi": 8
                }),
            )
            .unwrap();
        let transferred: Vec<String> =
            reply["bcs"].as_array().map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect()).unwrap_or_default();
        assert!(transferred.iter().any(|n| n.contains("sym_x")), "expected sym_x transfer in {transferred:?}");
        assert!(
            matches!(s.model.boundary_condition("ex911_sym_sym_x"), Some(BoundaryCondition::Symmetry { plane: fieldcraft_model::Symmetry::X, .. })),
            "expected cloned Symmetry::X BC"
        );
        assert!(transferred.iter().any(|n| n.contains("sym_y")), "expected sym_y transfer in {transferred:?}");
        assert!(
            matches!(s.model.boundary_condition("ex911_sym_sym_y"), Some(BoundaryCondition::Symmetry { plane: fieldcraft_model::Symmetry::Y, .. })),
            "expected cloned Symmetry::Y BC"
        );
        let load_step = s.model.step("Load").unwrap();
        assert!(load_step.boundary_conditions.contains("ex911_sym_sym_x"), "transferred sym_x BC must be attached to Load step");
        assert!(load_step.boundary_conditions.contains("ex911_sym_sym_y"), "transferred sym_y BC must be attached to Load step");
    }

    #[test]
    fn disambiguates_multiple_fronts_and_validates_tip_modes() {
        let mut s = Session::default();
        s.execute("mesh.crack_block", &base_params("c1")).unwrap();
        s.execute("mesh.crack_block", &base_params("c2")).unwrap();

        // Ambiguous without explicit front_set.
        let err = crate::native_fracture::resolve_crack_front_set_name(&s.model, None).unwrap_err();
        assert!(err.contains("c1_front") && err.contains("c2_front"), "{err}");
        assert!(!crate::native_fracture_eligible(&s, None));
        assert_eq!(crate::native_fracture::resolve_crack_front_set_name(&s.model, Some("c1_front")).unwrap().as_deref(), Some("c1_front"));

        // TipMode regime checks.
        let static_step = Step::new("S", Procedure::Static {});
        let nl_small = Step::new("NL", Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: false, ..NonlinearStatic::default() }));
        let nl_large = Step::new("NLG", Procedure::NonlinearStatic(NonlinearStatic { nonlinear_geometry: true, ..NonlinearStatic::default() }));

        assert!(crate::native_fracture::validate_tip_mode_for_step(TipMode::CollapsedQuarterPoint, &static_step).unwrap().is_empty());
        assert!(crate::native_fracture::validate_tip_mode_for_step(TipMode::CollapsedQuarterPoint, &nl_small).is_err());

        assert!(crate::native_fracture::validate_tip_mode_for_step(TipMode::CollapsedBluntingMidpoint, &nl_small).unwrap().is_empty());
        assert!(crate::native_fracture::validate_tip_mode_for_step(TipMode::CollapsedBluntingMidpoint, &nl_large).is_err());
        assert!(!crate::native_fracture::validate_tip_mode_for_step(TipMode::CollapsedBluntingMidpoint, &static_step).unwrap().is_empty());

        let kh_err = crate::native_fracture::validate_tip_mode_for_step(TipMode::KeyholeRootRadius(1e-4), &nl_large).unwrap_err();
        assert!(kh_err.contains("finite-strain keyhole"), "{kh_err}");
    }

    #[test]
    fn mesh_outdated_flags_stale_crack_block_after_size_or_host_change() {
        let mut s = Session::default();
        s.execute("mesh.crack_block", &base_params("c1")).unwrap();
        assert!(s.mesh_outdated().is_none());
        s.execute("mesh.size.global", &json!({"size": 5.0})).unwrap();
        let why = s.mesh_outdated().expect("crack block should be outdated after global size change");
        assert!(why.contains("c1"), "{why}");
    }

    #[test]
    fn actual_d_buf_responds_to_n_rings_and_rejects_coarse_host() {
        let r_box = 2.0e-3;
        // Ex 9.11: n_rings = 6, grading = 1.8 => default static halo stops at radii[5] ≈ 0.813 mm,
        // leaving d_buf ≈ 1.187 mm (must NOT be clamped down to 0.25 * r_box = 0.50 mm).
        let d_buf_6 = compute_actual_d_buf(0.0, r_box, 6, 1.8);
        assert!((d_buf_6 - 1.186_861_e-3).abs() < 1.0e-6, "expected ~1.187 mm, got {d_buf_6:.6e} m");
        assert!(d_buf_6 > 0.50e-3);

        // n_rings = 4 spills 1 ring into the 2-ring transition zone => r_halo = 1.75 mm, d_buf = 0.25 mm.
        let d_buf_4 = compute_actual_d_buf(0.0, r_box, 4, 1.8);
        assert!((d_buf_4 - 0.25e-3).abs() < 1.0e-9, "expected 0.25 mm, got {d_buf_4:.6e} m");

        // n_rings = 3 spills both transition rings => r_halo = r_box, d_buf = 0.0.
        let d_buf_3 = compute_actual_d_buf(0.0, r_box, 3, 1.8);
        assert_eq!(d_buf_3, 0.0);

        // n_rings = 11 => n_rings + MIN_TRANSITION_RINGS == 13, EPFM-promoted halo_rings = 11 => r_core.
        let d_buf_11 = compute_actual_d_buf(0.0, r_box, 11, 1.8);
        assert!((d_buf_11 - 0.50e-3).abs() < 1.0e-9, "expected 0.50 mm, got {d_buf_11:.6e} m");

        // n_rings >= 5: strict hard error against actual_d_buf; valid meshes in (0.50 mm, 1.187 mm] pass.
        assert!(check_cavity_dual_buffer("c1", 0.0, r_box, 6, 1.8, 1.0e-3).unwrap().is_none());
        let err_6 = check_cavity_dual_buffer("c1", 0.0, r_box, 6, 1.8, 1.2e-3).unwrap_err();
        assert!(err_6.to_string().contains("cavity_dual_buffer"), "{err_6}");

        // n_rings < 5: warns upfront when transition buffer >= h_host, hard-errors when 0.25 * r_box < h_host.
        let warn_4 = check_cavity_dual_buffer("c1", 0.0, r_box, 4, 1.8, 0.4e-3).unwrap().expect("expected warning for n_rings=4");
        assert!(warn_4.contains("rings <= 3") && warn_4.contains("n_rings >= 5"), "{warn_4}");
        let err_4 = check_cavity_dual_buffer("c1", 0.0, r_box, 4, 1.8, 0.6e-3).unwrap_err();
        assert!(err_4.to_string().contains("cavity_dual_buffer"), "{err_4}");

        // Verify `mesh.crack_block` rejects a host mesh with h_host (1.5 mm) > actual_d_buf (~1.187 mm)
        // for n_rings = 6 through the full command path.
        let mut s = Session::default();
        let coords = [
            [0.0, 0.0, 0.0],
            [1.5e-3, 0.0, 0.0],
            [1.5e-3, 0.0, 1.5e-3],
            [0.0, 0.0, 1.5e-3],
            [0.0, 1.5e-3, 0.0],
            [1.5e-3, 1.5e-3, 0.0],
            [1.5e-3, 1.5e-3, 1.5e-3],
            [0.0, 1.5e-3, 1.5e-3],
        ];
        for (i, xyz) in coords.iter().enumerate() {
            s.model.set_node((i + 1) as u32, *xyz).unwrap();
        }
        s.model.set_element(1, ElementKind::Hex8, vec![1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        let tag = s.model.geometry_tag(&GeometryRef::face("Host", "crack_cavity:c1_wall").unwrap()).unwrap();
        s.model.tag_element_face(1, 1, tag).unwrap();
        let cav = CrackCavityRecord {
            prefix: "c1".into(),
            host_body: "Host".into(),
            plane_origin: [0.0; 3],
            plane_u: [1.0, 0.0, 0.0],
            plane_v: [0.0, 0.0, -1.0],
            plane_normal: [0.0, 1.0, 0.0],
            curve_input: fieldcraft_model::CrackCurveInput::Constructor {
                curve_kind: "semi_elliptical_surface".into(),
                a: 10.0e-3,
                c: 20.0e-3,
                t: 40.0e-3,
                point: [0.0; 3],
                tangent: [1.0, 0.0, 0.0],
                crack_normal: [0.0, 1.0, 0.0],
            },
            biarcs: vec![BiarcSeg2::Line { start: [0.0, 0.0], end: [10.0e-3, 0.0], s0: 0.0, s1: 10.0e-3 }],
            r_box,
            eps_slit: 1.0e-6,
            delta_out: 0.1e-3,
            d_buf: 0.50e-3,
            wake_polygon: vec![],
            wall_descriptors: vec![fieldcraft_model::CavityWallDescriptor {
                face_label: "crack_cavity:c1_wall".into(),
                s0: 0.0,
                s1: 10.0e-3,
                geometry: fieldcraft_model::CavityWallGeometry::Cylinder { axis_origin: [0.0; 3], axis_dir: [1.0, 0.0, 0.0], radius: r_box },
            }],
            fingerprint: fieldcraft_model::CavityFingerprint { volume_delta: 1.0e-9, cavity_face_count: 1, wake_face_count: 0, surface_checksum: 1 },
        };
        s.model.add_crack_cavity(cav).unwrap();
        let err = s
            .execute(
                "mesh.crack_block",
                &json!({
                    "prefix": "c1",
                    "constructor": "semi_elliptical_surface",
                    "dimensions": {"a": 10.0, "c": 20.0},
                    "n_rings": 6,
                    "ring_grading": 1.8,
                    "n_sectors": 8,
                    "n_phi": 8
                }),
            )
            .unwrap_err();
        assert!(err.to_string().contains("cavity_dual_buffer"), "expected cavity_dual_buffer error, got {err}");
    }

    #[test]
    fn cleanup_prefix_preserves_host_tet10_elements_touching_wake_face() {
        let mut s = Session::default();
        s.execute("mesh.crack_block", &base_params("c1")).unwrap();
        // Append a synthetic host Tet10 element far outside the block and attach a face of it
        // to `c1_wake_face` and `c1_crack_face_loaded` (face-only sets, as cavity-bound runs do).
        let base_nid = 500_000u32;
        let host_eid = 500_000u32;
        let pts = [
            [1.0, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [1.0, 0.1, 0.0],
            [1.0, 0.0, 0.1],
            [1.05, 0.0, 0.0],
            [1.05, 0.05, 0.0],
            [1.0, 0.05, 0.0],
            [1.0, 0.0, 0.05],
            [1.05, 0.0, 0.05],
            [1.0, 0.05, 0.05],
        ];
        for (i, xyz) in pts.into_iter().enumerate() {
            s.model.set_node(base_nid + i as u32, xyz).unwrap();
        }
        let host_conn: Vec<u32> = (0..10).map(|i| base_nid + i).collect();
        s.model.set_element(host_eid, ElementKind::Tet10, host_conn).unwrap();
        let host_face = ElementFace { element: host_eid, face: 1 };
        s.model.add_set("c1_wake_face", Set { faces: vec![host_face], ..Set::default() }).unwrap();
        let mut union_faces = s.model.set("c1_crack_face").unwrap().faces.clone();
        union_faces.push(host_face);
        s.model.add_set("c1_crack_face_loaded", Set { faces: union_faces, ..Set::default() }).unwrap();
        let _ = s.model.remove_load("c1_crack_face_pressure");
        s.model.add_load("c1_crack_face_pressure", Load::Pressure { set: "c1_crack_face_loaded".into(), magnitude: 15.0e6 }).unwrap();

        let mut replace = base_params("c1");
        replace["replace"] = json!(true);
        let reply = s.execute("mesh.crack_block", &replace).unwrap();
        assert_eq!(reply["replaced"], true);
        assert!(s.model.element(host_eid).is_some(), "replace must preserve host Tet10 element touching c1_wake_face");
        assert!(s.model.set("c1_wake_face").is_none(), "stale c1_wake_face must be removed on replace");
        assert!(s.model.set("c1_crack_face_loaded").is_none(), "stale c1_crack_face_loaded must be removed on replace");
    }

    #[test]
    fn wake_face_prefix_isolation_c1_vs_c10() {
        assert!(matches_wake_face("crack_wake_pos:c1", "c1"));
        assert!(matches_wake_face("crack_wake_neg:c1#0", "c1"));
        assert!(!matches_wake_face("crack_wake_pos:c10", "c1"));
        assert!(!matches_wake_face("crack_wake_neg:c10#0", "c1"));
        assert!(!matches_wake_face("crack_wake_neg:c1_0", "c1"));
        assert!(matches_wake_face("crack_wake_pos:c10", "c10"));
        assert!(!matches_wake_face("crack_wake_pos:c1", "c10"));
    }

    #[test]
    fn hostile_params_never_panic() {
        let mut s = Session::default();
        for bad in [
            json!({"point": [0, 0, 0], "tangent": [1, 0, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": 10.0, "c": 20.0}}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [0, 0, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": 10.0, "c": 20.0}}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [0, 1, 0], "crack_normal": [0, 1, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": 10.0, "c": 20.0}}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [1, 0, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": -1.0, "c": 20.0}}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [1, 0, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": 10.0, "c": 20.0}, "tip_mode": "keyhole_root_radius"}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [1, 0, 0], "constructor": "semi_elliptical_surface", "dimensions": {"a": 10.0, "c": 20.0}, "bore_faces": ["a", "b", "c"]}),
            json!({"prefix": "bad", "point": [0, 0, 0], "tangent": [1, 0, 0], "constructor": "bogus", "dimensions": {"a": 10.0, "c": 20.0}}),
        ] {
            assert!(s.execute("mesh.crack_block", &bad).is_err(), "expected error for {bad}");
        }
        assert!(s.model.crack_blocks().is_empty());
    }

    #[test]
    fn post_merge_budget_guard_rejects_overflow() {
        assert!(check_combined_budget("c1", 47_000, 3_000, MAX_CRACK_ELEMENTS_WASM).is_ok());
        let err = check_combined_budget("c1", 47_000, 3_001, MAX_CRACK_ELEMENTS_WASM).unwrap_err().to_string();
        assert!(err.contains("50001") && err.contains("exceeds budget 50000"), "{err}");
    }

    fn push_quad_hex8(model: &mut Model, next_nid: &mut u32, eid: u32, dx: f64, dy: f64, dz: f64) -> ElementFace {
        let base = *next_nid;
        let pts = [[0.0, 0.0, 0.0], [dx, 0.0, 0.0], [dx, dy, 0.0], [0.0, dy, 0.0], [0.0, 0.0, dz], [dx, 0.0, dz], [dx, dy, dz], [0.0, dy, dz]];
        for (i, xyz) in pts.into_iter().enumerate() {
            model.set_node(base + i as u32, xyz).unwrap();
        }
        *next_nid += 8;
        let conn: Vec<u32> = (0..8).map(|i| base + i).collect();
        model.set_element(eid, ElementKind::Hex8, conn).unwrap();
        // Face 1 = bottom face (dx x dy).
        ElementFace { element: eid, face: 1 }
    }

    #[test]
    fn robust_face_edge_length_slit_cap_b1_aspect_ratio() {
        // (a) B1-proportioned tie skin: axial 4 mm, circumferential 0.14 mm, eps_slit = 7.1 um.
        let mut model_b1 = Model::default();
        let mut nid = 1u32;
        let mut faces_b1 = Vec::new();
        for eid in 1..=16u32 {
            faces_b1.push(push_quad_hex8(&mut model_b1, &mut nid, eid, 0.004, 0.00014, 0.001));
        }
        let h_b1 = robust_face_edge_length(&model_b1, &faces_b1).unwrap();
        assert!((h_b1 - 0.00014).abs() < 1e-9, "B1 h_robust={h_b1:.6e} must match short circ edge 1.4e-4");
        let eps_slit_b1 = 7.1e-6_f64;
        let tol_b1 = cavity_tie_position_tolerance(None, &model_b1, &faces_b1, None, 0.001, Some(eps_slit_b1));
        assert!(tol_b1 <= 0.4 * eps_slit_b1 + 1e-15, "B1 tol={tol_b1:.3e} must not bridge 2*eps_slit={:.3e}", 2.0 * eps_slit_b1);

        // (b) B0-proportioned 96-face skin with 2 symmetric 11 um sliver slices (16/96 = 16.7% faces,
        // 32/384 = 8.33% edges > p5): median of per-face mins must stay ~1.0 mm.
        let mut model_b0 = Model::default();
        let mut nid0 = 1u32;
        let mut faces_b0 = Vec::new();
        for eid in 1..=96u32 {
            let short = if eid <= 16 { 11.0e-6 } else { 1.0e-3 };
            faces_b0.push(push_quad_hex8(&mut model_b0, &mut nid0, eid, short, 1.0e-3, 1.0e-3));
        }
        let h_b0 = robust_face_edge_length(&model_b0, &faces_b0).unwrap();
        assert!((h_b0 - 1.0e-3).abs() < 1e-9, "B0 h_robust={h_b0:.6e} collapsed due to sliver slices");
        let eps_slit_b0 = 0.100e-3_f64;
        let tol_b0 = cavity_tie_position_tolerance(None, &model_b0, &faces_b0, None, 0.001, Some(eps_slit_b0));
        assert!(tol_b0 <= 0.4 * eps_slit_b0 + 1e-15 && tol_b0 > 1.0e-5, "unexpected B0 tol={tol_b0:.3e}");

        // (c) Explicit position_tolerance override is honored verbatim.
        let custom = 1.234e-5_f64;
        let tol_custom = cavity_tie_position_tolerance(Some(custom), &model_b0, &faces_b0, None, 0.001, Some(eps_slit_b0));
        assert_eq!(tol_custom, custom);
    }
}

fn check_combined_budget(prefix: &str, host_elems: usize, block_elems: usize, budget: usize) -> Result<()> {
    let actual_combined = host_elems.saturating_add(block_elems);
    if actual_combined > budget {
        return Err(EngineError::Params(format!(
            "cavity crack block `{prefix}` combined element count ({actual_combined}) exceeds budget {budget} (host={host_elems}, block={block_elems})"
        )));
    }
    Ok(())
}
