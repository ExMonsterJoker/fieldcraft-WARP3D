//! Initial fields mapped from another analysis (#160): `model.initial_field.map` interpolates a
//! solved step's nodal temperature or stress (of another `.fieldcraft` model, on another mesh,
//! or of this one) onto this model's nodes, as the temperature or residual stress a static step
//! starts from ([`fieldcraft_model::initial`]); `model.initial_field.delete` removes one.
//!
//! Each target node is located in a solid element of the source mesh and takes the element's
//! shape-function interpolation of the source's nodal values there
//! ([`fieldcraft_fem::transfer`]): exact for uniform and linear fields on any two meshes. A node
//! just outside the source (a curved face meshed coarser there) takes the value at the closest
//! point of the closest element within `tolerance`; a node farther out gets no value and is
//! counted as unmapped.

use std::collections::BTreeMap;

use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldProcess, WeldSide, YieldInput, evaluate_annex9d};
use fieldcraft_fem::transfer::Locator;
use fieldcraft_io::roots::Access;
use fieldcraft_model::{InitialField, Model};
use fieldcraft_solver::StepResult as Implicit;
use serde_json::{Value, json};

use super::{file_param, name, opt, req};
use crate::requirement::Requirement;
use crate::{CommandKind, CommandSpec, EngineError, Result, Session, StepResult};

pub const MAP: CommandSpec = CommandSpec {
    id: "model.initial_field.map",
    label: "Map Initial Field",
    params: r#"{"name": "Residual", "quantity": "temperature" | "stress", "step": "Cool", "file": "moulding.fieldcraft", "frame": 12, "set": "part", "tolerance": 0.5} — interpolates step `step`'s nodal temperature (a heat transfer step's frame, the last when `frame` is left out, or a coupled temperature–displacement step's) or nodal stress (a static step's) from the model in `file` (its saved results, solved from its current definition; this model's when `file` is left out) onto this model's nodes (those of `set`, or every node of a solid element), by the shape functions of the source element holding each node: the temperature static steps measure thermal strain from, or the residual stress they start from. Nodes outside the source mesh by at most `tolerance` (a length; a quarter of the source's mean element size by default) take the value at the closest point; nodes farther out get none. Replaces a field of that name. Replies with the counts mapped `inside` and `nearby`, `unmapped`, and the largest distance"#,
    form: Some(super::forms::INITIAL_FIELD_MAP),
    kind: CommandKind::Model,
    requires: &[Requirement::Mesh],
    run: map,
};

pub const DELETE: CommandSpec = CommandSpec {
    id: "model.initial_field.delete",
    label: "Delete Initial Field",
    params: r#"{"name": "Residual"} — removes the initial field"#,
    form: Some(super::forms::INITIAL_FIELD_DELETE),
    kind: CommandKind::Model,
    requires: &[],
    run: |s: &mut Session, p: &Value| {
        s.model.remove_initial_field(name(p)?)?;
        Ok(Value::Null)
    },
};

pub const WELD_RESIDUAL: CommandSpec = CommandSpec {
    id: "model.initial_field.weld_residual",
    label: "Generate Weld Residual Stress",
    params: r#"{"name": "WeldResidual", "joint_type": "pipe_girth" | "pipe_seam" | "plate_butt", "material": "ferritic" | "austenitic", "groove": "single_v" | "double_v", "heat_treatment": "as_welded" | "pwht", "yield_strength": 3.0e8, "yield_is_actual": true, "weld_side": "x0_at_inner" | "x0_at_outer" | "x0_at_bottom" | "x0_at_top", "heat_input": {"mode": "explicit", "j_per_m": 1.2e6} | {"mode": "table_9d_1m", "process": "smaw" | "saw" | "gtaw" | "gmaw"}, "set": "weld_zone"} — evaluates API 579-1 (2021) Annex 9D weld residual stress at target nodes, rotates into global [xx, yy, zz, xy, xz, yz] Voigt order, and writes InitialField::Stress"#,
    form: Some(super::forms::INITIAL_FIELD_WELD_RESIDUAL),
    kind: CommandKind::Model,
    requires: &[Requirement::Mesh],
    run: weld_residual,
};

/// The default tolerance, as a fraction of the source's mean element size.
const DEFAULT_TOLERANCE: f64 = 0.25;

/// Target nodes located between two checks for cancellation.
const CHECK_EVERY: usize = 4096;

fn map(s: &mut Session, p: &Value) -> Result<Value> {
    let field_name = name(p)?.to_string();
    let stress = match req::<String>(p, "quantity")?.as_str() {
        "temperature" => false,
        "stress" => true,
        _ => return Err(EngineError::invalid("quantity", "must be `temperature` or `stress`")),
    };
    let step: String = req(p, "step")?;
    let frame: Option<usize> = opt(p, "frame")?;
    let set: Option<String> = opt(p, "set")?;
    let tolerance: Option<f64> = opt(p, "tolerance")?;
    if let Some(t) = tolerance
        && !(t >= 0.0 && t.is_finite())
    {
        return Err(EngineError::invalid("tolerance", "must be a length of zero or more"));
    }
    // The source: another model's file, or this model.
    let (file_model, source, label) = match opt::<String>(p, "file")? {
        Some(_) => {
            let path = super::file::absolute(&file_param(s, p, "file", Access::Read)?);
            let bytes = super::file::read_file(&path, fieldcraft_io::MAX_FILE_BYTES)?;
            let file = fieldcraft_io::read(&bytes).map_err(|e| EngineError::Params(format!("{path}: {e}")))?;
            let stored = file
                .results
                .iter()
                .find(|r| r.result.step() == step)
                .ok_or_else(|| EngineError::invalid("step", format!("`{path}` keeps no results of a step `{}`", short(&step))))?;
            if fieldcraft_io::results::definition_hash(&file.model, &step, &file.geometry) != Some(stored.definition) {
                return Err(EngineError::invalid(
                    "step",
                    format!("the results of step `{step}` in `{path}` were solved from another definition than its model's; solve it again and save"),
                ));
            }
            let fieldcraft_io::results::Solved::Implicit(result) = &stored.result else {
                return Err(not_implicit(&step));
            };
            (Some(file.model), values(result, stress, frame)?, format!("{path}, step {step}"))
        }
        None => {
            let result = s.result(&step).ok_or_else(|| EngineError::invalid("step", format!("step `{}` has no current result", short(&step))))?;
            result.on_mesh("model.initial_field.map")?;
            let StepResult::Implicit(result) = result.as_ref() else {
                return Err(not_implicit(&step));
            };
            (None, values(result, stress, frame)?, format!("step {step}"))
        }
    };
    let source_model = file_model.as_ref().unwrap_or(&s.model);
    let label = match frame {
        Some(f) => format!("{label}, frame {f}"),
        None => label,
    };
    // The source's solid elements whose nodes all have a value, and those values (a
    // temperature in the first component).
    let value_at = |n: &u32| match &source {
        InitialField::Temperature { values, .. } => values.get(n).map(|t| [*t, 0.0, 0.0, 0.0, 0.0, 0.0]),
        InitialField::Stress { values, .. } => values.get(n).copied(),
    };
    let mut elements = Vec::new();
    let mut element_values = Vec::new();
    for e in source_model.elements().values().filter(|e| e.kind.dimension() == 3) {
        let xyz: Option<Vec<[f64; 3]>> = e.nodes.iter().map(|n| source_model.node(*n).map(|x| x.xyz)).collect();
        let at: Option<Vec<[f64; 6]>> = e.nodes.iter().map(value_at).collect();
        if let (Some(xyz), Some(at)) = (xyz, at) {
            elements.push((e.kind, xyz));
            element_values.push(at);
        }
    }
    if elements.is_empty() {
        return Err(EngineError::invalid("step", "the source has no solid elements with values to map from"));
    }
    let locator = Locator::new(elements).map_err(|e| EngineError::Params(format!("the source mesh: {e}")))?;
    let tolerance = tolerance.unwrap_or(DEFAULT_TOLERANCE * locator.mean_size());
    // The target nodes.
    let targets = target_nodes(&s.model, set.as_deref())?;
    let (mut inside, mut nearby, mut unmapped, mut farthest) = (0usize, 0usize, 0usize, 0.0f64);
    let mut mapped = BTreeMap::new();
    for (i, label) in targets.iter().enumerate() {
        if i % CHECK_EVERY == 0 {
            fieldcraft_model::progress::check()?;
        }
        let Some(x) = s.model.node(*label).map(|n| n.xyz) else { continue };
        let Some(hit) = locator.locate(x, tolerance) else {
            unmapped += 1;
            continue;
        };
        if hit.distance > 0.0 {
            nearby += 1;
            farthest = farthest.max(hit.distance);
        } else {
            inside += 1;
        }
        let Some(at) = element_values.get(hit.element) else { continue };
        let mut v = [0.0; 6];
        for (a, w) in at.iter().zip(&hit.weights) {
            for k in 0..6 {
                v[k] += w * a[k];
            }
        }
        mapped.insert(*label, v);
    }
    if inside + nearby == 0 {
        return Err(EngineError::Params(format!(
            "none of the {} target nodes lies in the source mesh or within the tolerance of it; are the two in the same place and units?",
            targets.len()
        )));
    }
    let field = if stress {
        InitialField::Stress { values: mapped, source: label.clone() }
    } else {
        InitialField::Temperature { values: mapped.into_iter().map(|(n, v)| (n, v[0])).collect(), source: label.clone() }
    };
    let kind = field.kind();
    s.model.set_initial_field(&field_name, field)?;
    let mut warnings = Vec::new();
    if unmapped > 0 {
        warnings
            .push(format!("{unmapped} of the {} target nodes are farther than the tolerance from the source mesh and got no value", targets.len()));
    }
    Ok(json!({
        "name": field_name,
        "quantity": kind,
        "source": label,
        "inside": inside,
        "nearby": nearby,
        "unmapped": unmapped,
        "max_distance": farthest,
        "tolerance": tolerance,
        "warnings": warnings,
    }))
}

/// At most 64 characters of a name, for messages.
fn short(name: &str) -> String {
    name.chars().take(64).collect()
}

fn not_implicit(step: &str) -> EngineError {
    EngineError::Params(format!(
        "not supported yet: mapping from an explicit or fluid step (`{}`); map from a static, heat transfer or coupled step",
        short(step)
    ))
}

/// The nodal stresses (`stress`) or temperatures in a step's result, as a field with no source.
fn values(r: &Implicit, stress: bool, frame: Option<usize>) -> Result<InitialField> {
    let what = if stress { "stresses" } else { "temperatures" };
    let wrong = |is: &str| EngineError::invalid("step", format!("step `{}` is {is}; it has no nodal {what}", short(r.step())));
    let source = String::new();
    match (stress, r) {
        (false, Implicit::Heat(h)) => {
            let at = match frame {
                Some(f) => h.frames.get(f).ok_or_else(|| {
                    EngineError::invalid("frame", format!("step `{}` has frames 0 to {}", short(&h.step), h.frames.len().saturating_sub(1)))
                })?,
                None => h.frames.last().ok_or_else(|| wrong("empty"))?,
            };
            Ok(InitialField::Temperature { values: h.nodes.iter().copied().zip(at.iter().copied()).collect(), source })
        }
        (false, Implicit::Static(st)) => {
            let t = st.temperature.as_ref().ok_or_else(|| wrong("a static step without temperatures"))?;
            refuse_frame(frame)?;
            Ok(InitialField::Temperature { values: st.nodes.iter().copied().zip(t.iter().copied()).collect(), source })
        }
        (true, Implicit::Static(st)) => {
            refuse_frame(frame)?;
            Ok(InitialField::Stress { values: st.nodes.iter().copied().zip(st.stress.iter().copied()).collect(), source })
        }
        (_, Implicit::Heat(_)) => Err(wrong("a heat transfer step")),
        (_, Implicit::Frequency(_) | Implicit::Buckling(_)) => Err(wrong("a frequency or buckling step")),
        (_, Implicit::Cavity(_)) => Err(wrong("a cavity step")),
        (_, Implicit::Driven(_)) => Err(wrong("a driven step")),
        (_, Implicit::Harmonic(_)) => Err(wrong("a harmonic step")),
        (_, Implicit::Magnetostatic(_)) => Err(wrong("a magnetostatic step")),
    }
}

fn refuse_frame(frame: Option<usize>) -> Result<()> {
    match frame {
        Some(_) => Err(EngineError::invalid("frame", "only a heat transfer step has frames to choose from")),
        None => Ok(()),
    }
}

/// The nodes of `set`, or every node of a solid element, ascending.
fn target_nodes(model: &Model, set: Option<&str>) -> Result<Vec<u32>> {
    let nodes: Vec<u32> = match set {
        Some(name) => model.resolve_set(name).map_err(|e| EngineError::invalid("set", e.to_string()))?.nodes,
        None => {
            let mut all: Vec<u32> = model.elements().values().filter(|e| e.kind.dimension() == 3).flat_map(|e| e.nodes.iter().copied()).collect();
            all.sort_unstable();
            all.dedup();
            all
        }
    };
    if nodes.is_empty() {
        return Err(EngineError::invalid("set", "there are no target nodes (the model has no solid elements, or the set no nodes)"));
    }
    Ok(nodes)
}

fn vec_norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn vec_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vec_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize_dir(key: &str, v: [f64; 3]) -> Result<[f64; 3]> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(EngineError::invalid(key, "direction vector must be finite"));
    }
    let n = vec_norm(v);
    if n <= 1.0e-12 {
        return Err(EngineError::invalid(key, "direction vector must have non-zero length"));
    }
    Ok([v[0] / n, v[1] / n, v[2] / n])
}

fn finite_xyz(key: &str, v: [f64; 3]) -> Result<[f64; 3]> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(EngineError::invalid(key, "coordinates must be finite"));
    }
    Ok(v)
}

fn finite_scalar(key: &str, v: f64) -> Result<f64> {
    if !v.is_finite() {
        return Err(EngineError::invalid(key, "must be finite"));
    }
    Ok(v)
}

fn parse_heat_input(p: &Value) -> Result<HeatInputSpec> {
    let hi: Value = req(p, "heat_input")?;
    let mode = hi.get("mode").and_then(Value::as_str).ok_or_else(|| EngineError::invalid("heat_input", "missing `mode`"))?;
    match mode {
        "explicit" => {
            let j_per_m = hi
                .get("j_per_m")
                .and_then(Value::as_f64)
                .ok_or_else(|| EngineError::invalid("heat_input", "explicit mode requires numeric `j_per_m`"))?;
            Ok(HeatInputSpec::ExplicitJPerM(j_per_m))
        }
        "table_9d_1m" => {
            let proc_str =
                hi.get("process").and_then(Value::as_str).ok_or_else(|| EngineError::invalid("heat_input", "table_9d_1m mode requires `process`"))?;
            let process = match proc_str {
                "smaw" => WeldProcess::Smaw,
                "saw" => WeldProcess::Saw,
                "gtaw" => WeldProcess::Gtaw,
                "gmaw" => WeldProcess::Gmaw,
                _ => {
                    return Err(EngineError::invalid(
                        "heat_input",
                        format!("unsupported Table 9D.1M process `{proc_str}`; expected smaw, saw, gtaw, or gmaw"),
                    ));
                }
            };
            Ok(HeatInputSpec::Table9D1MDefault { process })
        }
        _ => Err(EngineError::invalid("heat_input", format!("unknown heat_input mode `{mode}`"))),
    }
}

fn rotate_local_to_voigt(ep: [f64; 3], et: [f64; 3], ex: [f64; 3], sp: f64, st: f64, sx: f64) -> [f64; 6] {
    let s = |i: usize, j: usize| sp * ep[i] * ep[j] + st * et[i] * et[j] + sx * ex[i] * ex[j];
    [s(0, 0), s(1, 1), s(2, 2), s(0, 1), s(0, 2), s(1, 2)]
}

fn weld_residual(s: &mut Session, p: &Value) -> Result<Value> {
    let field_name = name(p)?.to_string();
    let set: Option<String> = opt(p, "set")?;
    let joint_type: String = req(p, "joint_type")?;
    let material = match req::<String>(p, "material")?.as_str() {
        "ferritic" => WeldMaterial::Ferritic,
        "austenitic" => WeldMaterial::Austenitic,
        other => return Err(EngineError::invalid("material", format!("expected `ferritic` or `austenitic`, got `{other}`"))),
    };
    let groove = match req::<String>(p, "groove")?.as_str() {
        "single_v" => GrooveKind::SingleV,
        "double_v" => GrooveKind::DoubleV,
        other => return Err(EngineError::invalid("groove", format!("expected `single_v` or `double_v`, got `{other}`"))),
    };
    let heat_treatment = match req::<String>(p, "heat_treatment")?.as_str() {
        "as_welded" => HeatTreatment::AsWelded,
        "pwht" => HeatTreatment::Pwht,
        other => return Err(EngineError::invalid("heat_treatment", format!("expected `as_welded` or `pwht`, got `{other}`"))),
    };
    let yield_strength_pa: f64 = req(p, "yield_strength")?;
    let yield_is_actual: bool = req(p, "yield_is_actual")?;
    let yield_in = if yield_is_actual { YieldInput::Actual(yield_strength_pa) } else { YieldInput::MinimumSpecified(yield_strength_pa) };
    let weld_side = match req::<String>(p, "weld_side")?.as_str() {
        "x0_at_inner" => WeldSide::X0AtInner,
        "x0_at_outer" => WeldSide::X0AtOuter,
        "x0_at_bottom" => WeldSide::X0AtBottom,
        "x0_at_top" => WeldSide::X0AtTop,
        other => return Err(EngineError::invalid("weld_side", format!("invalid weld_side `{other}`"))),
    };

    enum Frame {
        PipeGirth { axis_origin: [f64; 3], axis_dir: [f64; 3], weld_plane_offset: f64, inner_radius_m: f64, thickness_m: f64, weld_side: WeldSide },
        PipeSeam { axis_origin: [f64; 3], axis_dir: [f64; 3], seam_unit: [f64; 3], inner_radius_m: f64, thickness_m: f64, weld_side: WeldSide },
        PlateButt { origin: [f64; 3], ep: [f64; 3], et: [f64; 3], ex: [f64; 3], thickness_m: f64, weld_side: WeldSide },
    }

    let (joint, frame) = match joint_type.as_str() {
        "pipe_girth" => {
            let axis_origin = finite_xyz("axis_origin", req(p, "axis_origin")?)?;
            let axis_dir = normalize_dir("axis_dir", req(p, "axis_dir")?)?;
            let weld_plane_offset = finite_scalar("weld_plane_offset", req(p, "weld_plane_offset")?)?;
            let inner_radius_m: f64 = req(p, "inner_radius")?;
            let thickness_m: f64 = req(p, "thickness")?;
            let weld_width_m: f64 = req(p, "weld_width")?;
            let heat_input = parse_heat_input(p)?;
            (
                WeldJoint::PipeGirth { inner_radius_m, thickness_m, weld_width_m, groove, weld_side, heat_input },
                Frame::PipeGirth { axis_origin, axis_dir, weld_plane_offset, inner_radius_m, thickness_m, weld_side },
            )
        }
        "pipe_seam" => {
            let axis_origin = finite_xyz("axis_origin", req(p, "axis_origin")?)?;
            let axis_dir = normalize_dir("axis_dir", req(p, "axis_dir")?)?;
            let seam_raw = finite_xyz("seam_dir", req(p, "seam_dir")?)?;
            let proj_z = vec_dot(seam_raw, axis_dir);
            let seam_perp = [seam_raw[0] - proj_z * axis_dir[0], seam_raw[1] - proj_z * axis_dir[1], seam_raw[2] - proj_z * axis_dir[2]];
            let seam_unit = normalize_dir("seam_dir", seam_perp)
                .map_err(|_| EngineError::invalid("seam_dir", "seam_dir must not be parallel to axis_dir or zero-length"))?;
            let inner_radius_m: f64 = req(p, "inner_radius")?;
            let thickness_m: f64 = req(p, "thickness")?;
            let weld_width_m: f64 = req(p, "weld_width")?;
            (
                WeldJoint::PipeSeam { inner_radius_m, thickness_m, weld_width_m, groove, weld_side },
                Frame::PipeSeam { axis_origin, axis_dir, seam_unit, inner_radius_m, thickness_m, weld_side },
            )
        }
        "plate_butt" => {
            let origin = finite_xyz("origin", req(p, "origin")?)?;
            let ep = normalize_dir("weld_dir", req(p, "weld_dir")?)?;
            let ex = normalize_dir("through_thickness_dir", req(p, "through_thickness_dir")?)?;
            if vec_dot(ep, ex).abs() > 1.0e-6 {
                return Err(EngineError::invalid("through_thickness_dir", "weld_dir and through_thickness_dir must be orthogonal"));
            }
            let et = normalize_dir("weld_dir", vec_cross(ex, ep))?;
            let thickness_m: f64 = req(p, "thickness")?;
            let weld_width_m: f64 = req(p, "weld_width")?;
            (WeldJoint::PlateButt { thickness_m, weld_width_m, groove, weld_side }, Frame::PlateButt { origin, ep, et, ex, thickness_m, weld_side })
        }
        other => return Err(EngineError::invalid("joint_type", format!("expected `pipe_girth`, `pipe_seam`, or `plate_butt`, got `{other}`"))),
    };

    let targets = target_nodes(&s.model, set.as_deref())?;
    let mut values = BTreeMap::new();
    let mut warnings = Vec::new();
    let mut warned = std::collections::BTreeSet::new();

    for (i, label) in targets.iter().enumerate() {
        if i % CHECK_EVERY == 0 {
            fieldcraft_model::progress::check()?;
        }
        let Some(pos) = s.model.node(*label).map(|n| n.xyz) else { continue };
        let (x_m, y_m, ep, et, ex) = match &frame {
            Frame::PipeGirth { axis_origin, axis_dir, weld_plane_offset, inner_radius_m, thickness_m, weld_side } => {
                let d = [pos[0] - axis_origin[0], pos[1] - axis_origin[1], pos[2] - axis_origin[2]];
                let z = vec_dot(d, *axis_dir);
                let r_vec = [d[0] - z * axis_dir[0], d[1] - z * axis_dir[1], d[2] - z * axis_dir[2]];
                let r = vec_norm(r_vec);
                if r <= 1.0e-12 {
                    return Err(EngineError::invalid("axis_origin", format!("node {label} lies on the pipe axis (r <= 1e-12 m)")));
                }
                let er = [r_vec[0] / r, r_vec[1] / r, r_vec[2] / r];
                let etheta = vec_cross(*axis_dir, er);
                let x = match weld_side {
                    WeldSide::X0AtInner => r - *inner_radius_m,
                    WeldSide::X0AtOuter => (*inner_radius_m + *thickness_m) - r,
                    _ => return Err(EngineError::invalid("weld_side", "pipe_girth requires x0_at_inner or x0_at_outer")),
                };
                let y = (z - *weld_plane_offset).abs();
                (x, y, etheta, *axis_dir, er)
            }
            Frame::PipeSeam { axis_origin, axis_dir, seam_unit, inner_radius_m, thickness_m, weld_side } => {
                let d = [pos[0] - axis_origin[0], pos[1] - axis_origin[1], pos[2] - axis_origin[2]];
                let z = vec_dot(d, *axis_dir);
                let r_vec = [d[0] - z * axis_dir[0], d[1] - z * axis_dir[1], d[2] - z * axis_dir[2]];
                let r = vec_norm(r_vec);
                if r <= 1.0e-12 {
                    return Err(EngineError::invalid("axis_origin", format!("node {label} lies on the pipe axis (r <= 1e-12 m)")));
                }
                let er = [r_vec[0] / r, r_vec[1] / r, r_vec[2] / r];
                let etheta = vec_cross(*axis_dir, er);
                let x = match weld_side {
                    WeldSide::X0AtInner => r - *inner_radius_m,
                    WeldSide::X0AtOuter => (*inner_radius_m + *thickness_m) - r,
                    _ => return Err(EngineError::invalid("weld_side", "pipe_seam requires x0_at_inner or x0_at_outer")),
                };
                let rm = *inner_radius_m + 0.5 * *thickness_m;
                let y = rm * vec_dot(er, *seam_unit).clamp(-1.0, 1.0).acos();
                (x, y, *axis_dir, etheta, er)
            }
            Frame::PlateButt { origin, ep, et, ex, thickness_m, weld_side } => {
                let d = [pos[0] - origin[0], pos[1] - origin[1], pos[2] - origin[2]];
                let proj_x = vec_dot(d, *ex);
                let x = match weld_side {
                    WeldSide::X0AtBottom => proj_x,
                    WeldSide::X0AtTop => *thickness_m - proj_x,
                    _ => return Err(EngineError::invalid("weld_side", "plate_butt requires x0_at_bottom or x0_at_top")),
                };
                let y = vec_dot(d, *et).abs();
                (x, y, *ep, *et, *ex)
            }
        };

        let out = evaluate_annex9d(&joint, material, yield_in, heat_treatment, x_m, y_m).map_err(|e| EngineError::Params(e.to_string()))?;
        for w in out.warnings {
            if warned.insert(w.clone()) {
                warnings.push(w);
            }
        }
        values.insert(*label, rotate_local_to_voigt(ep, et, ex, out.stress.parallel_pa, out.stress.transverse_pa, out.stress.through_wall_pa));
    }

    let node_count = values.len();
    let source = format!("annex9d:{joint_type}");
    s.model.set_initial_field(&field_name, InitialField::Stress { values, source })?;
    Ok(json!({
        "name": field_name,
        "node_count": node_count,
        "warnings": warnings,
    }))
}

#[cfg(test)]
mod tests {
    use ffs_part9::{GrooveKind, HeatInputSpec, HeatTreatment, WeldJoint, WeldMaterial, WeldSide, YieldInput, evaluate_annex9d};
    use serde_json::json;

    use super::{rotate_local_to_voigt, vec_cross, vec_dot};
    use crate::{Session, StepResult};

    const L: f64 = 0.4;
    const W: f64 = 0.1;
    const E: f64 = 2e11;
    const NU: f64 = 0.3;
    const ALPHA: f64 = 1.2e-5;
    const T_REF: f64 = 293.15;

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fieldcraft-initial-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A bar [0, L] × [0, W] × [0, W] in SI meshed with `kind` in `divisions`, its material,
    /// a solid section and its six faces named f1…f6 (f6 at x = 0, f4 at x = L).
    fn bar(s: &mut Session, kind: &str, divisions: [u32; 3]) {
        bar_of(s, kind, divisions, L);
    }

    fn bar_of(s: &mut Session, kind: &str, divisions: [u32; 3], l: f64) {
        let corners = [[0.0, 0.0, 0.0], [l, 0.0, 0.0], [l, W, 0.0], [0.0, W, 0.0], [0.0, 0.0, W], [l, 0.0, W], [l, W, W], [0.0, W, W]];
        let faces = json!({"1": "f1", "2": "f2", "3": "f3", "4": "f4", "5": "f5", "6": "f6"});
        let face = |f: &str| json!({"name": f, "geometry": [{"body": "Bar", "face": f}]});
        s.run_script(&json!([
            {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
            {"command": "mesh.block", "params": {"body": "Bar", "kind": kind, "corners": corners, "divisions": divisions, "faces": faces}},
            {"command": "model.set.create", "params": {"name": "all", "geometry": [{"body": "Bar"}]}},
            {"command": "model.set.create", "params": face("f6")},
            {"command": "model.set.create", "params": face("f4")},
            {"command": "model.set.create", "params": {"name": "skin", "geometry": (1..=6).map(|i| json!({"body": "Bar", "face": format!("f{i}")})).collect::<Vec<_>>()}},
            {"command": "model.material.create", "params": {"name": "Mat", "elastic": {"type": "isotropic", "young": E, "poisson": NU},
                "thermal": {"conductivity": 45, "expansion": ALPHA, "reference_temperature": T_REF}}},
            {"command": "model.section.create", "params": {"name": "solid", "set": "all", "material": "Mat", "kind": {"type": "solid"}, "formulation": {}}},
        ]))
        .unwrap();
    }

    /// The source: a hex20 bar conducting between 300 K at x = 0 and 400 K at x = L (a linear
    /// temperature), and the same bar clamped all round and warmed uniformly to 400 K (a
    /// uniform hydrostatic stress −E α ΔT / (1 − 2ν)), both solved and saved to `path`.
    fn source(path: &str) -> Session {
        let mut s = Session::default();
        bar(&mut s, "hex20", [4, 2, 2]);
        s.run_script(&json!([
            {"command": "model.boundary_condition.create", "params": {"name": "Cold", "type": "temperature", "target": {"set": "f6"}, "value": 300}},
            {"command": "model.boundary_condition.create", "params": {"name": "Hot", "type": "temperature", "target": {"set": "f4"}, "value": 400}},
            {"command": "model.step.create", "params": {"name": "Heat", "procedure": {"type": "heat_transfer"}, "boundary_conditions": ["Cold", "Hot"]}},
            {"command": "model.boundary_condition.create", "params": {"name": "Clamp", "type": "fixed", "target": {"set": "skin"}}},
            {"command": "model.load.create", "params": {"name": "Warm", "type": "temperature", "target": {"set": "all"}, "value": 400}},
            {"command": "model.step.create", "params": {"name": "Squeeze", "procedure": {"type": "static"}, "boundary_conditions": ["Clamp"], "loads": ["Warm"]}},
        ]))
        .unwrap();
        s.execute("solve.heat", &json!({"step": "Heat"})).unwrap();
        s.execute("solve.static", &json!({"step": "Squeeze"})).unwrap();
        s.execute("file.save", &json!({"path": path})).unwrap();
        s
    }

    fn squeeze() -> f64 {
        -E * ALPHA * (400.0 - T_REF) / (1.0 - 2.0 * NU)
    }

    #[test]
    fn uniform_and_linear_fields_map_exactly_onto_another_mesh() {
        let dir = scratch("exact");
        let file = dir.join("source.fieldcraft").to_string_lossy().into_owned();
        source(&file);
        // The target: the same bar in tet10, with other divisions (no node in common but the
        // corners).
        let mut t = Session::default();
        bar(&mut t, "tet10", [3, 3, 1]);
        let r = t.execute("model.initial_field.map", &json!({"name": "Ejected", "quantity": "temperature", "file": file, "step": "Heat"})).unwrap();
        let nodes = t.model.nodes().len();
        assert_eq!((r["inside"].as_u64(), r["nearby"].as_u64(), r["unmapped"].as_u64()), (Some(nodes as u64), Some(0), Some(0)), "{r}");
        let Some(fieldcraft_model::InitialField::Temperature { values, source }) = t.model.initial_field("Ejected").cloned() else { panic!() };
        assert!(source.ends_with("source.fieldcraft, step Heat"), "{source}");
        let mut worst = 0.0f64;
        for (label, v) in &values {
            let x = t.model.node(*label).unwrap().xyz[0];
            worst = worst.max((v - (300.0 + 100.0 * x / L)).abs());
        }
        assert!(worst < 1e-9, "linear temperature: off by {worst:e} K");
        t.execute("model.initial_field.map", &json!({"name": "Residual", "quantity": "stress", "file": file, "step": "Squeeze"})).unwrap();
        let Some(fieldcraft_model::InitialField::Stress { values, .. }) = t.model.initial_field("Residual").cloned() else { panic!() };
        assert_eq!(values.len(), nodes);
        let want = [squeeze(), squeeze(), squeeze(), 0.0, 0.0, 0.0];
        let worst = values.values().flat_map(|s| s.iter().zip(want).map(|(a, b)| (a - b).abs())).fold(0.0f64, f64::max);
        assert!(worst < 1e-7 * squeeze().abs(), "uniform stress: off by {worst:e} Pa");
        // A static step of the target starts from it: clamped all round, nothing moves and the
        // stress is the mapped one.
        t.run_script(&json!([
            {"command": "model.boundary_condition.create", "params": {"name": "Clamp", "type": "fixed", "target": {"set": "skin"}}},
            {"command": "model.step.create", "params": {"name": "Hold", "procedure": {"type": "static"}, "boundary_conditions": ["Clamp"]}},
            {"command": "model.initial_field.delete", "params": {"name": "Ejected"}},
        ]))
        .unwrap();
        t.execute("solve.static", &json!({"step": "Hold"})).unwrap();
        let Some(StepResult::Implicit(fieldcraft_solver::StepResult::Static(st))) = t.result("Hold").map(|r| r.as_ref().clone()) else { panic!() };
        let worst = st.stress.iter().flat_map(|s| s.iter().zip(want).map(|(a, b)| (a - b).abs())).fold(0.0f64, f64::max);
        assert!(worst < 1e-6 * squeeze().abs(), "solved stress: off by {worst:e} Pa");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_field_maps_from_this_model_and_nodes_outside_are_counted() {
        let dir = scratch("self");
        let file = dir.join("source.fieldcraft").to_string_lossy().into_owned();
        let mut s = source(&file);
        let r = s.execute("model.initial_field.map", &json!({"name": "T0", "quantity": "temperature", "step": "Heat"})).unwrap();
        assert_eq!((r["unmapped"].as_u64(), r["nearby"].as_u64()), (Some(0), Some(0)), "{r}");
        assert_eq!(s.model.initial_field("T0").map(|f| f.source()), Some("step Heat"));
        // The heat step takes no initial fields, so its result stays current.
        assert!(s.result("Heat").is_some());
        // A target 2 % longer than the source: its far end is 8 mm outside, within the default
        // tolerance (a quarter of the source's 100 mm elements) at the closest point's 400 K.
        let mut t = Session::default();
        bar_of(&mut t, "hex8", [5, 1, 1], 1.02 * L);
        let r = t.execute("model.initial_field.map", &json!({"name": "T0", "quantity": "temperature", "file": file, "step": "Heat"})).unwrap();
        assert_eq!((r["nearby"].as_u64(), r["unmapped"].as_u64()), (Some(4), Some(0)), "{r}");
        assert!((r["max_distance"].as_f64().unwrap() - 0.02 * L).abs() < 1e-12, "{r}");
        assert!((r["tolerance"].as_f64().unwrap() - 0.025).abs() < 1e-12, "{r}");
        let Some(fieldcraft_model::InitialField::Temperature { values, .. }) = t.model.initial_field("T0") else { panic!() };
        assert!(values.iter().all(|(n, v)| t.model.node(*n).unwrap().xyz[0] < L || (v - 400.0).abs() < 1e-9));
        // Within a tighter tolerance those nodes get no value, and the reply says so.
        let r = t
            .execute("model.initial_field.map", &json!({"name": "T0", "quantity": "temperature", "file": file, "step": "Heat", "tolerance": 0.001}))
            .unwrap();
        assert_eq!((r["nearby"].as_u64(), r["unmapped"].as_u64()), (Some(0), Some(4)), "{r}");
        assert!(r["warnings"][0].as_str().unwrap().contains("4 of the 24 target nodes"), "{r}");
        assert_eq!(t.model.initial_field("T0").map(|f| f.len()), Some(20));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hostile_parameters_are_refused() {
        let dir = scratch("hostile");
        let file = dir.join("source.fieldcraft").to_string_lossy().into_owned();
        let mut s = source(&file);
        let missing = dir.join("missing.fieldcraft").to_string_lossy().into_owned();
        for (p, why) in [
            (json!({"name": "F", "step": "Heat"}), "quantity"),
            (json!({"name": "F", "quantity": "pressure", "step": "Heat"}), "quantity"),
            (json!({"name": "F", "quantity": "temperature"}), "step"),
            (json!({"name": "F", "quantity": "temperature", "step": "Nope"}), "no current result"),
            (json!({"name": "F", "quantity": "stress", "step": "Heat"}), "no nodal stresses"),
            (json!({"name": "F", "quantity": "temperature", "step": "Squeeze"}), "no nodal temperatures"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "frame": 5}), "frame"),
            (json!({"name": "F", "quantity": "stress", "step": "Squeeze", "frame": 0}), "frame"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "tolerance": -1}), "tolerance"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "set": "nope"}), "set"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "file": missing}), "missing.fieldcraft"),
            (json!({"name": "F", "quantity": "temperature", "step": "Nope", "file": file}), "keeps no results"),
            (json!({"name": "1 bad", "quantity": "temperature", "step": "Heat"}), "name"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "frame": -3}), "frame"),
            (json!({"name": "F", "quantity": "temperature", "step": "Heat", "tolerance": "x"}), "tolerance"),
        ] {
            let e = s.execute("model.initial_field.map", &p).unwrap_err().to_string();
            assert!(e.contains(why), "{p}: {e}");
        }
        // A target set far from the source (the edit leaves this model's results stale, so map
        // from the file).
        s.execute("mesh.node.add", &json!({"label": 99_999, "xyz": [5.0, 5.0, 5.0]})).unwrap();
        s.execute("model.set.create", &json!({"name": "far", "nodes": [99_999]})).unwrap();
        let p = json!({"name": "F", "quantity": "temperature", "file": file, "step": "Heat", "set": "far"});
        let e = s.execute("model.initial_field.map", &p).unwrap_err().to_string();
        assert!(e.contains("none of the 1 target nodes"), "{e}");
        assert!(s.model.initial_fields().is_empty());
        assert!(s.execute("model.initial_field.delete", &json!({"name": "F"})).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn weld_residual_rotated_cylinder_and_hostile_inputs() {
        let mut s = Session::default();
        // Build a single hex8 element whose nodes lie on a cylinder tilted around X by 45 deg
        // (axis_dir = [0, 1, 1]/sqrt(2)) at radius r = 0.205 m (inner_radius = 0.200, t = 0.010).
        let k = std::f64::consts::FRAC_1_SQRT_2;
        let coords = [
            [0.200, 0.0, 0.0],
            [0.210, 0.0, 0.0],
            [0.210, 0.01 * k, 0.01 * k],
            [0.200, 0.01 * k, 0.01 * k],
            [0.0, 0.200 * k, -0.200 * k],
            [0.0, 0.210 * k, -0.210 * k],
            [0.0, 0.210 * k + 0.01 * k, -0.210 * k + 0.01 * k],
            [0.0, 0.200 * k + 0.01 * k, -0.200 * k + 0.01 * k],
        ];
        s.run_script(&json!([
            {"command": "model.units", "params": {"system": "m-kg-s-N-Pa"}},
            {"command": "mesh.node.add", "params": {"label": 1, "xyz": coords[0]}},
            {"command": "mesh.node.add", "params": {"label": 2, "xyz": coords[1]}},
            {"command": "mesh.node.add", "params": {"label": 3, "xyz": coords[2]}},
            {"command": "mesh.node.add", "params": {"label": 4, "xyz": coords[3]}},
            {"command": "mesh.node.add", "params": {"label": 5, "xyz": coords[4]}},
            {"command": "mesh.node.add", "params": {"label": 6, "xyz": coords[5]}},
            {"command": "mesh.node.add", "params": {"label": 7, "xyz": coords[6]}},
            {"command": "mesh.node.add", "params": {"label": 8, "xyz": coords[7]}},
            {"command": "mesh.element.add", "params": {"label": 1, "kind": "hex8", "nodes": [1, 2, 3, 4, 5, 6, 7, 8]}},
            {"command": "model.set.create", "params": {"name": "half", "nodes": [1, 2, 3, 4]}},
        ]))
        .unwrap();

        let reply = s
            .execute(
                "model.initial_field.weld_residual",
                &json!({
                    "name": "GirthWRS",
                    "joint_type": "pipe_girth",
                    "material": "ferritic",
                    "groove": "single_v",
                    "heat_treatment": "as_welded",
                    "yield_strength": 300.0e6,
                    "yield_is_actual": true,
                    "weld_side": "x0_at_inner",
                    "heat_input": {"mode": "explicit", "j_per_m": 1.5e6},
                    "axis_origin": [0.0, 0.0, 0.0],
                    "axis_dir": [0.0, k, k],
                    "weld_plane_offset": 0.0,
                    "inner_radius": 0.200,
                    "thickness": 0.010,
                    "weld_width": 0.012
                }),
            )
            .unwrap();
        assert_eq!(reply["node_count"], 8);
        let Some(fieldcraft_model::InitialField::Stress { values, source }) = s.model.initial_field("GirthWRS") else { panic!() };
        assert_eq!(source, "annex9d:pipe_girth");
        // Node 2 (at x=t) has er = [1, 0, 0], e_theta = [0, -k, k], e_z = [0, k, k] with sigma_t != sigma_p -> non-zero yz shear!
        let s2 = values[&2];
        assert!(s2[5].abs() > 1.0e6, "expected non-zero yz shear on rotated cylinder, got {s2:?}");
        // Node 6 (at x=t) has er = [0, k, -k], e_theta = [-1, 0, 0], e_z = [0, k, k] -> non-zero yz from sigma_t!
        let s6 = values[&6];
        assert!(s6[5].abs() > 1.0e6, "expected non-zero yz shear at node 6, got {s6:?}");

        // Set scoping: only 4 nodes populated.
        let reply_set = s
            .execute(
                "model.initial_field.weld_residual",
                &json!({
                    "name": "GirthSet",
                    "set": "half",
                    "joint_type": "pipe_girth",
                    "material": "ferritic",
                    "groove": "single_v",
                    "heat_treatment": "pwht",
                    "yield_strength": 300.0e6,
                    "yield_is_actual": true,
                    "weld_side": "x0_at_inner",
                    "heat_input": {"mode": "table_9d_1m", "process": "smaw"},
                    "axis_origin": [0.0, 0.0, 0.0],
                    "axis_dir": [0.0, k, k],
                    "weld_plane_offset": 0.0,
                    "inner_radius": 0.200,
                    "thickness": 0.010,
                    "weld_width": 0.012
                }),
            )
            .unwrap();
        assert_eq!(reply_set["node_count"], 4);

        // Hostile inputs: austenitic + pwht, zero axis_dir, non-orthogonal plate vectors.
        assert!(
            s.execute(
                "model.initial_field.weld_residual",
                &json!({
                    "name": "BadPwht",
                    "joint_type": "pipe_girth",
                    "material": "austenitic",
                    "groove": "single_v",
                    "heat_treatment": "pwht",
                    "yield_strength": 300.0e6,
                    "yield_is_actual": true,
                    "weld_side": "x0_at_inner",
                    "heat_input": {"mode": "table_9d_1m", "process": "gtaw"},
                    "axis_origin": [0.0, 0.0, 0.0],
                    "axis_dir": [0.0, k, k],
                    "weld_plane_offset": 0.0,
                    "inner_radius": 0.200,
                    "thickness": 0.010,
                    "weld_width": 0.012
                }),
            )
            .is_err()
        );
        assert!(
            s.execute(
                "model.initial_field.weld_residual",
                &json!({
                    "name": "BadPlate",
                    "joint_type": "plate_butt",
                    "material": "ferritic",
                    "groove": "double_v",
                    "heat_treatment": "as_welded",
                    "yield_strength": 300.0e6,
                    "yield_is_actual": true,
                    "weld_side": "x0_at_bottom",
                    "origin": [0.0, 0.0, 0.0],
                    "weld_dir": [1.0, 0.0, 0.0],
                    "through_thickness_dir": [0.5, 0.0, 1.0],
                    "thickness": 0.010,
                    "weld_width": 0.012
                }),
            )
            .is_err()
        );
    }

    #[test]
    fn weld_residual_arbitrary_3d_axis_exact_voigt_rotation() {
        let mut s = Session::default();
        // Cylinder axis tilted off all three coordinate axes: e_z = [1/3, 2/3, 2/3].
        let axis_origin = [0.5, -0.25, 0.75];
        let ez = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        // Orthonormal radial basis vectors perpendicular to ez:
        // u1 = [-2, 1, 0]/sqrt(5), u2 = ez x u1 = [-2, -4, 5]/(3*sqrt(5))
        let s5 = 5.0_f64.sqrt();
        let u1 = [-2.0 / s5, 1.0 / s5, 0.0];
        let u2 = vec_cross(ez, u1);
        let ri = 0.200;
        let t = 0.020;
        let w = 0.016;
        let offset = 0.024;
        let sy = 320.0e6;
        let hi_j_per_m = 1.6e6;

        let make_pt = |r: f64, theta: f64, z_axial: f64| -> [f64; 3] {
            let (st, ct) = theta.sin_cos();
            let er = [ct * u1[0] + st * u2[0], ct * u1[1] + st * u2[1], ct * u1[2] + st * u2[2]];
            [axis_origin[0] + z_axial * ez[0] + r * er[0], axis_origin[1] + z_axial * ez[1] + r * er[1], axis_origin[2] + z_axial * ez[2] + r * er[2]]
        };

        // 8-node hex8 spanning two radii, two angles, two axial positions around the tilted cylinder.
        let sample_specs = [
            (ri, 0.35_f64, 0.024_f64),
            (ri + t, 0.35, 0.024),
            (ri + t, 0.45, 0.024),
            (ri, 0.45, 0.024),
            (ri, 0.35, 0.044),
            (ri + t, 0.35, 0.044),
            (ri + t, 0.45, 0.044),
            (ri, 0.45, 0.044),
        ];
        s.execute("model.units", &json!({"system": "m-kg-s-N-Pa"})).unwrap();
        for (idx, &(r, th, z)) in sample_specs.iter().enumerate() {
            s.execute("mesh.node.add", &json!({"label": (idx + 1) as u32, "xyz": make_pt(r, th, z)})).unwrap();
        }
        s.execute("mesh.element.add", &json!({"label": 1, "kind": "hex8", "nodes": [1, 2, 3, 4, 5, 6, 7, 8]})).unwrap();

        // 1. PipeGirth verification against exact Q * diag(sigma_p, sigma_t, 0) * Q^T
        s.execute(
            "model.initial_field.weld_residual",
            &json!({
                "name": "TiltedGirth",
                "joint_type": "pipe_girth",
                "material": "ferritic",
                "groove": "single_v",
                "heat_treatment": "as_welded",
                "yield_strength": sy,
                "yield_is_actual": true,
                "weld_side": "x0_at_inner",
                "heat_input": {"mode": "explicit", "j_per_m": hi_j_per_m},
                "axis_origin": axis_origin,
                "axis_dir": ez,
                "weld_plane_offset": offset,
                "inner_radius": ri,
                "thickness": t,
                "weld_width": w
            }),
        )
        .unwrap();
        let Some(fieldcraft_model::InitialField::Stress { values: girth_vals, .. }) = s.model.initial_field("TiltedGirth") else {
            panic!("missing TiltedGirth");
        };
        let girth_joint = WeldJoint::PipeGirth {
            inner_radius_m: ri,
            thickness_m: t,
            weld_width_m: w,
            groove: GrooveKind::SingleV,
            weld_side: WeldSide::X0AtInner,
            heat_input: HeatInputSpec::ExplicitJPerM(hi_j_per_m),
        };
        for (idx, &(r, th, z)) in sample_specs.iter().enumerate() {
            let lbl = (idx + 1) as u32;
            let (st, ct) = th.sin_cos();
            let er = [ct * u1[0] + st * u2[0], ct * u1[1] + st * u2[1], ct * u1[2] + st * u2[2]];
            let etheta = vec_cross(ez, er);
            let out =
                evaluate_annex9d(&girth_joint, WeldMaterial::Ferritic, YieldInput::Actual(sy), HeatTreatment::AsWelded, r - ri, (z - offset).abs())
                    .unwrap();
            let expected = rotate_local_to_voigt(etheta, ez, er, out.stress.parallel_pa, out.stress.transverse_pa, out.stress.through_wall_pa);
            let actual = girth_vals[&lbl];
            for comp in 0..6 {
                assert!(
                    (actual[comp] - expected[comp]).abs() <= 1.0e-6 * sy,
                    "TiltedGirth node {lbl} comp {comp}: actual={} vs expected={}",
                    actual[comp],
                    expected[comp]
                );
            }
            if idx == 5 {
                assert!(
                    actual[3].abs() > 1.0e6 && actual[4].abs() > 1.0e6 && actual[5].abs() > 1.0e6,
                    "expected all shear terms > 1 MPa: {actual:?}"
                );
            }
        }

        // 2. PipeSeam verification against exact Q * diag(sigma_p, sigma_t, 0) * Q^T
        s.execute(
            "model.initial_field.weld_residual",
            &json!({
                "name": "TiltedSeam",
                "joint_type": "pipe_seam",
                "material": "ferritic",
                "groove": "double_v",
                "heat_treatment": "as_welded",
                "yield_strength": sy,
                "yield_is_actual": true,
                "weld_side": "x0_at_inner",
                "axis_origin": axis_origin,
                "axis_dir": ez,
                "seam_dir": u1,
                "inner_radius": ri,
                "thickness": t,
                "weld_width": 0.15
            }),
        )
        .unwrap();
        let Some(fieldcraft_model::InitialField::Stress { values: seam_vals, .. }) = s.model.initial_field("TiltedSeam") else {
            panic!("missing TiltedSeam");
        };
        let seam_joint = WeldJoint::PipeSeam {
            inner_radius_m: ri,
            thickness_m: t,
            weld_width_m: 0.15,
            groove: GrooveKind::DoubleV,
            weld_side: WeldSide::X0AtInner,
        };
        let rm = ri + 0.5 * t;
        for (idx, &(r, th, _z)) in sample_specs.iter().enumerate() {
            let lbl = (idx + 1) as u32;
            let (st, ct) = th.sin_cos();
            let er = [ct * u1[0] + st * u2[0], ct * u1[1] + st * u2[1], ct * u1[2] + st * u2[2]];
            let etheta = vec_cross(ez, er);
            let y_arc = rm * vec_dot(er, u1).clamp(-1.0, 1.0).acos();
            let out = evaluate_annex9d(&seam_joint, WeldMaterial::Ferritic, YieldInput::Actual(sy), HeatTreatment::AsWelded, r - ri, y_arc).unwrap();
            let expected = rotate_local_to_voigt(ez, etheta, er, out.stress.parallel_pa, out.stress.transverse_pa, out.stress.through_wall_pa);
            let actual = seam_vals[&lbl];
            for comp in 0..6 {
                assert!(
                    (actual[comp] - expected[comp]).abs() <= 1.0e-6 * sy,
                    "TiltedSeam node {lbl} comp {comp}: actual={} vs expected={}",
                    actual[comp],
                    expected[comp]
                );
            }
            if idx == 1 {
                assert!(
                    actual[3].abs() > 1.0e6 && actual[4].abs() > 1.0e6 && actual[5].abs() > 1.0e6,
                    "expected all shear terms > 1 MPa: {actual:?}"
                );
            }
        }
    }
}
