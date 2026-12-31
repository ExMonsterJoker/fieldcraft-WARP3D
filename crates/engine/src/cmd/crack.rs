//! Parametric curvature-safe `Hex20` crack-tube mesher command (`mesh.crack`).

use std::collections::BTreeMap;

use fieldcraft_mesh::crack::{
    CrackMesh, CrackParams, CrackTemplate, MidsidePosition, TipConnectivity, WallSide, generate_crack_mesh, max_crack_elements, validate_params,
};
use fieldcraft_model::units::Quantity;
use fieldcraft_model::{BoundaryCondition, ElementFace, ElementKind, Procedure, Set, Symmetry, Target};
use serde_json::{Value, json};

use crate::{CommandKind, CommandSpec, EngineError, Result, Session};

pub const CRACK: CommandSpec = CommandSpec {
    id: "mesh.crack",
    label: "Crack Mesh Template",
    params: r#"{"template": "plate_surface|plate_through|pipe_axial|pipe_circumferential", "wall_side"?: "id|od", "a": length, "c"?: length, "t": length, "width"?: length, "height"?: length, "r_i"?: length, "length"?: length, "tip_connectivity"?: "untied|tied", "midside_position"?: "midpoint|quarter_point", "tube_radius_ratio"?: 0.05, "n_rings"?: 6, "ring_grading"?: 1.8, "n_sectors"?: 8, "n_phi"?: 20, "phi_clustering"?: 1.75, "apply_symmetry_bcs"?: true} — generates a curvature-safe 20-node hexahedral (Hex20) crack-tube mesh for stationary single-front cracks. Replaces the whole mesh in one undo step with canonical sets (`crack_front`, `crack_face`, `crack_ligament`, `crack_ring_1..=crack_ring_N`, `crack_tube`, optional `crack_tip_tied`, `sym_crack_plane`, `sym_midplane`, `load_end`, `fix_rigid_z`, and `bore_wall`/`outer_wall` on pipes) and optional symmetry BCs respecting the `ang_slot == 0` single-node Ring-1 rule. Refuses if non-canonical user sets or node-specific step limits reference the replaced mesh"#,
    form: Some(super::forms::CRACK),
    kind: CommandKind::Model,
    requires: &[],
    run: generate,
};

const CANONICAL_SETS: &[&str] = &[
    "crack_front",
    "crack_face",
    "crack_ligament",
    "crack_tube",
    "crack_tip_tied",
    "sym_crack_plane",
    "sym_midplane",
    "bore_wall",
    "outer_wall",
    "load_end",
    "fix_rigid_z",
];

const CANONICAL_BCS: &[&str] = &["crack_sym_plane", "crack_sym_midplane", "crack_fix_rigid"];

fn is_canonical_set_name(name: &str) -> bool {
    if CANONICAL_SETS.contains(&name) {
        return true;
    }
    name.strip_prefix("crack_ring_").is_some_and(|rest| !rest.is_empty() && rest.parse::<usize>().is_ok_and(|n| n >= 1))
}

fn parse_template(p: &Value) -> Result<CrackTemplate> {
    let raw = super::opt::<&str>(p, "template")?.unwrap_or("plate_surface");
    match raw {
        "plate_surface" => Ok(CrackTemplate::PlateSurface),
        "plate_through" => Ok(CrackTemplate::PlateThrough),
        "pipe_axial" => Ok(CrackTemplate::PipeAxial),
        "pipe_circumferential" => Ok(CrackTemplate::PipeCircumferential),
        _ => Err(EngineError::invalid("template", "must be `plate_surface`, `plate_through`, `pipe_axial`, or `pipe_circumferential`")),
    }
}

fn parse_wall_side(p: &Value) -> Result<WallSide> {
    match super::opt::<&str>(p, "wall_side")?.unwrap_or("id") {
        "id" => Ok(WallSide::Id),
        "od" => Ok(WallSide::Od),
        _ => Err(EngineError::invalid("wall_side", "must be `id` or `od`")),
    }
}

fn parse_tip_connectivity(p: &Value) -> Result<TipConnectivity> {
    match super::opt::<&str>(p, "tip_connectivity")?.unwrap_or("untied") {
        "untied" => Ok(TipConnectivity::Untied),
        "tied" => Ok(TipConnectivity::Tied),
        _ => Err(EngineError::invalid("tip_connectivity", "must be `untied` or `tied`")),
    }
}

fn parse_midside_position(p: &Value) -> Result<MidsidePosition> {
    match super::opt::<&str>(p, "midside_position")?.unwrap_or("midpoint") {
        "midpoint" => Ok(MidsidePosition::Midpoint),
        "quarter_point" => Ok(MidsidePosition::QuarterPoint),
        _ => Err(EngineError::invalid("midside_position", "must be `midpoint` or `quarter_point`")),
    }
}

fn parse_usize_field(p: &Value, key: &str, default: usize) -> Result<usize> {
    let Some(v) = p.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    let Some(n) = v.as_u64() else {
        return Err(EngineError::invalid(key, "must be a positive integer"));
    };
    usize::try_from(n).map_err(|_| EngineError::invalid(key, "integer out of range"))
}

fn parse_f64_field(p: &Value, key: &str, default: f64) -> Result<f64> {
    let Some(v) = p.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| EngineError::invalid(key, "must be a finite number"))
}

fn parse_bool_field(p: &Value, key: &str, default: bool) -> Result<bool> {
    let Some(v) = p.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    v.as_bool().ok_or_else(|| EngineError::invalid(key, "must be true or false"))
}

fn parse_req_si_length(p: &Value, key: &str) -> Result<f64> {
    let v: f64 = super::req(p, key)?;
    if !v.is_finite() {
        return Err(EngineError::invalid(key, "must be a finite number"));
    }
    Ok(v)
}

fn parse_opt_si_length(p: &Value, key: &str) -> Result<Option<f64>> {
    let Some(v) = super::opt::<f64>(p, key)? else {
        return Ok(None);
    };
    if !v.is_finite() {
        return Err(EngineError::invalid(key, "must be a finite number"));
    }
    Ok(Some(v))
}

fn parse_crack_params(p: &Value) -> Result<CrackParams> {
    let template = parse_template(p)?;
    let wall_side = parse_wall_side(p)?;
    let a = parse_req_si_length(p, "a")?;
    let t = parse_req_si_length(p, "t")?;
    let c = if template == CrackTemplate::PlateThrough { None } else { Some(parse_req_si_length(p, "c")?) };
    let (width, height, r_i, length) = match template {
        CrackTemplate::PlateSurface | CrackTemplate::PlateThrough => {
            (Some(parse_req_si_length(p, "width")?), Some(parse_req_si_length(p, "height")?), None, None)
        }
        CrackTemplate::PipeAxial | CrackTemplate::PipeCircumferential => {
            (None, None, Some(parse_req_si_length(p, "r_i")?), Some(parse_req_si_length(p, "length")?))
        }
    };
    let _ = parse_opt_si_length(p, "c")?;

    Ok(CrackParams {
        template,
        wall_side,
        a,
        c,
        t,
        width,
        height,
        r_i,
        length,
        tip_connectivity: parse_tip_connectivity(p)?,
        midside_position: parse_midside_position(p)?,
        tube_radius_ratio: parse_f64_field(p, "tube_radius_ratio", 0.05)?,
        n_rings: parse_usize_field(p, "n_rings", 6)?,
        ring_grading: parse_f64_field(p, "ring_grading", 1.8)?,
        n_sectors: parse_usize_field(p, "n_sectors", 8)?,
        n_phi: parse_usize_field(p, "n_phi", 20)?,
        phi_clustering: parse_f64_field(p, "phi_clustering", 1.75)?,
        apply_symmetry_bcs: parse_bool_field(p, "apply_symmetry_bcs", true)?,
    })
}

fn map_mesh_error(err: fieldcraft_mesh::Error) -> EngineError {
    EngineError::Params(err.to_string())
}

fn check_replacement_safety(s: &Session, n_nodes: usize) -> Result<()> {
    if s.model.nodes().is_empty() && s.model.elements().is_empty() {
        return Ok(());
    }
    for (name, set) in s.model.sets() {
        if is_canonical_set_name(name) {
            continue;
        }
        if !set.geometry.is_empty() || !set.nodes.is_empty() || !set.elements.is_empty() || !set.faces.is_empty() || !set.edges.is_empty() {
            return Err(EngineError::Params(format!(
                "mesh.crack would replace mesh selections of set `{name}`; remove non-canonical sets or start a new model first"
            )));
        }
    }
    for step in s.model.steps() {
        if let Procedure::NonlinearStatic(nl) = &step.procedure
            && nl.arc_length.as_ref().is_some_and(|a| a.displacement_limit.is_some())
        {
            return Err(EngineError::Params(format!(
                "mesh.crack would retarget the node-specific displacement limit of step `{}`; remove the limit first",
                step.name
            )));
        }
    }
    for (name, point) in s.model.reference_points() {
        if (point.label as usize) <= n_nodes {
            return Err(EngineError::Params(format!("generated crack node {} collides with reference point `{name}`", point.label)));
        }
    }
    Ok(())
}

fn install_canonical_sets(model: &mut fieldcraft_model::Model, mesh: &CrackMesh) -> Result<Vec<Value>> {
    let mut sets_summary = Vec::new();
    let mut all_names: BTreeMap<String, Set> = BTreeMap::new();

    for (name, nodes) in &mesh.sets.node_sets {
        let shifted: Vec<u32> = nodes.iter().map(|&id| id + 1).collect();
        all_names.entry(name.clone()).or_default().nodes = shifted;
    }
    for (name, elems) in &mesh.sets.element_sets {
        let shifted: Vec<u32> = elems.iter().map(|&id| id + 1).collect();
        all_names.entry(name.clone()).or_default().elements = shifted;
    }
    for (name, faces) in &mesh.sets.face_sets {
        let shifted: Vec<ElementFace> = faces.iter().map(|&(eid, face)| ElementFace { element: eid + 1, face }).collect();
        all_names.entry(name.clone()).or_default().faces = shifted;
    }

    for (name, set) in all_names {
        let n_nodes = set.nodes.len();
        let n_elems = set.elements.len();
        let n_faces = set.faces.len();
        if model.set(&name).is_some() {
            model.replace_set(&name, set)?;
        } else {
            model.add_set(&name, set)?;
        }
        sets_summary.push(json!({"name": name, "nodes": n_nodes, "elements": n_elems, "faces": n_faces}));
    }
    Ok(sets_summary)
}

fn install_default_symmetry_bcs(model: &mut fieldcraft_model::Model, template: CrackTemplate) -> Result<Vec<&'static str>> {
    let (crack_plane, mid_plane, rigid_vals) = match template {
        CrackTemplate::PlateSurface | CrackTemplate::PipeAxial => (Symmetry::Y, Symmetry::X, [None, None, Some(0.0), None, None, None]),
        CrackTemplate::PipeCircumferential => (Symmetry::X, Symmetry::Y, [None, None, Some(0.0), None, None, None]),
        CrackTemplate::PlateThrough => (Symmetry::Y, Symmetry::Z, [Some(0.0), None, None, None, None, None]),
    };
    let specs = [
        ("crack_sym_plane", BoundaryCondition::Symmetry { target: Target::Set("sym_crack_plane".into()), plane: crack_plane }),
        ("crack_sym_midplane", BoundaryCondition::Symmetry { target: Target::Set("sym_midplane".into()), plane: mid_plane }),
        ("crack_fix_rigid", BoundaryCondition::Displacement { target: Target::Set("fix_rigid_z".into()), values: rigid_vals }),
    ];
    let mut names = Vec::with_capacity(specs.len());
    for (name, bc) in specs {
        let _ = model.remove_boundary_condition(name);
        model.add_boundary_condition(name, bc)?;
        names.push(name);
    }
    Ok(names)
}

fn generate(s: &mut Session, p: &Value) -> Result<Value> {
    let params = parse_crack_params(p)?;
    let summary = validate_params(&params).map_err(map_mesh_error)?;
    let cap = max_crack_elements().min(s.limits.max_import_elements);
    if summary.estimated_elements > cap {
        return Err(EngineError::Params(format!("crack mesh requires {} elements, exceeding session limit {cap}", summary.estimated_elements)));
    }

    let mesh = generate_crack_mesh(&params).map_err(map_mesh_error)?;
    check_replacement_safety(s, mesh.points.len())?;

    let replaced = json!({"nodes": s.model.nodes().len(), "elements": s.model.elements().len()});
    let results_stale: Vec<String> = s.solved_steps().map(str::to_string).collect();

    let mut model = s.model.without_mesh();
    let existing_canonical: Vec<String> = model.sets().keys().filter(|name| is_canonical_set_name(name)).cloned().collect();
    for name in existing_canonical {
        let _ = model.remove_set(&name);
    }
    if params.apply_symmetry_bcs {
        for bc_name in CANONICAL_BCS {
            let _ = model.remove_boundary_condition(bc_name);
        }
    }

    for (idx, &xyz) in mesh.points.iter().enumerate() {
        let label = u32::try_from(idx + 1).map_err(|_| EngineError::Params("crack node count exceeds u32 label space".into()))?;
        model.set_node(label, xyz)?;
    }
    for (idx, conn) in mesh.elements.iter().enumerate() {
        let label = u32::try_from(idx + 1).map_err(|_| EngineError::Params("crack element count exceeds u32 label space".into()))?;
        let nodes: Vec<u32> = conn.iter().map(|&nid| nid + 1).collect();
        model.set_element(label, ElementKind::Hex20, nodes)?;
    }

    let sets_summary = install_canonical_sets(&mut model, &mesh)?;
    let bcs_added = if params.apply_symmetry_bcs { install_default_symmetry_bcs(&mut model, params.template)? } else { Vec::new() };

    s.model = model;

    let tip_str = match params.tip_connectivity {
        TipConnectivity::Untied => "untied",
        TipConnectivity::Tied => "tied",
    };
    let midside_str = match params.midside_position {
        MidsidePosition::Midpoint => "midpoint",
        MidsidePosition::QuarterPoint => "quarter_point",
    };

    Ok(json!({
        "nodes": mesh.points.len(),
        "elements": mesh.elements.len(),
        "sets": sets_summary,
        "bcs": bcs_added,
        "a_over_t": mesh.summary.a_over_t,
        "a_over_c": mesh.summary.a_over_c,
        "ri_over_t": mesh.summary.ri_over_t,
        "r_box_over_a": mesh.summary.r_box_over_a,
        "curvature_clamped": mesh.summary.curvature_clamped,
        "tip_connectivity": tip_str,
        "midside_position": midside_str,
        "replaced": replaced,
        "results_stale": results_stale,
    }))
}

fn convert_preview_length(p: &Value, key: &str, display: &fieldcraft_model::units::DisplaySystem) -> Option<f64> {
    let val = p.get(key)?;
    if val.is_null() {
        return None;
    }
    crate::units::read(val, Quantity::Length, display)?.ok()
}

/// Constant-time ($O(1)$) live preview note for the `mesh.crack` form, converting typed
/// dimensions from `s.units()` to SI and reporting dimensionless ratios and element count.
pub fn crack_preview_note(s: &Session, p: &Value) -> Option<(String, Option<String>)> {
    let mut si_p = p.clone();
    if let Some(obj) = si_p.as_object_mut() {
        for key in ["a", "c", "t", "width", "height", "r_i", "length"] {
            if let Some(si_val) = convert_preview_length(p, key, s.units()) {
                obj.insert(key.to_string(), json!(si_val));
            }
        }
    }

    let params = match parse_crack_params(&si_p) {
        Ok(v) => v,
        Err(e) => return Some(("Crack mesh preview: enter valid template dimensions".into(), Some(e.to_string()))),
    };
    match validate_params(&params) {
        Ok(summary) => {
            let mut parts = vec![format!("a/t = {:.3}", summary.a_over_t)];
            if let Some(ac) = summary.a_over_c {
                parts.push(format!("a/c = {ac:.3}"));
            }
            if let Some(rit) = summary.ri_over_t {
                parts.push(format!("R_i/t = {rit:.2}"));
            }
            let clamp_tag = if summary.curvature_clamped { " (curvature-clamped)" } else { "" };
            parts.push(format!("R_box/a = {:.4}{clamp_tag}", summary.r_box_over_a));
            parts.push(format!("~{} Hex20 elements", summary.estimated_elements));
            let warn = if summary.estimated_elements > 50_000 {
                Some(format!("Estimated mesh has {} elements (> 50,000); generation and solve may take a while", summary.estimated_elements))
            } else {
                None
            };
            Some((parts.join("  |  "), warn))
        }
        Err(e) => Some(("Crack mesh preview: invalid geometry".into(), Some(e.to_string()))),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn generates_all_four_templates_converts_units_and_exposes_collapsed_wedges() {
        let mut s = Session::default();
        // Default display preset is mm-t-s-N-MPa: pass dimensions in mm.
        let cases = [
            json!({"template": "plate_surface", "a": 10.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0}),
            json!({"template": "plate_through", "a": 12.0, "t": 10.0, "width": 100.0, "height": 100.0}),
            json!({"template": "pipe_axial", "wall_side": "id", "a": 6.0, "c": 30.0, "t": 20.0, "r_i": 200.0, "length": 160.0}),
            json!({"template": "pipe_circumferential", "wall_side": "od", "a": 5.0, "c": 25.0, "t": 20.0, "r_i": 200.0, "length": 160.0, "tip_connectivity": "tied", "midside_position": "midpoint"}),
        ];

        for params in cases {
            let res = s.execute("mesh.crack", &params).unwrap();
            assert!(res["nodes"].as_u64().unwrap() > 0);
            assert!(res["elements"].as_u64().unwrap() > 0);
            assert!(s.model.set("crack_front").is_some());
            assert!(s.model.set("crack_face").is_some());
            assert!(s.model.set("crack_ring_1").is_some());
            assert!(s.model.set("sym_crack_plane").is_some());
            assert_eq!(s.model.set("crack_tip_tied").is_some(), params.get("tip_connectivity").and_then(Value::as_str) == Some("tied"));

            let q = s.execute("mesh.quality", &json!({})).unwrap();
            assert!(q["collapsed_wedges"].as_u64().unwrap() > 0, "{q}");
            assert_eq!(q["invalid"]["count"].as_u64().unwrap(), 0, "{q}");
            assert_eq!(q["undetermined"]["count"].as_u64().unwrap(), 0, "{q}");
        }

        // `midside_position: "quarter_point"` in legacy `templates.rs` now places Ring-1 outer
        // circumferential mid-sides on straight chords and copies collapsed-tip axial sagitta onto
        // Ring-1 outer axial mid-sides (Issue #59), so strict factorized Bernstein certification
        // succeeds with zero invalid/undetermined elements.
        let qp_res = s
            .execute(
                "mesh.crack",
                &json!({
                    "template": "pipe_circumferential",
                    "wall_side": "od",
                    "a": 5.0,
                    "c": 25.0,
                    "t": 20.0,
                    "r_i": 200.0,
                    "length": 160.0,
                    "tip_connectivity": "tied",
                    "midside_position": "quarter_point",
                }),
            )
            .unwrap();
        assert!(qp_res["nodes"].as_u64().unwrap() > 0);
        assert!(qp_res["elements"].as_u64().unwrap() > 0);
        assert!(s.model.set("crack_tip_tied").is_some());
        let qp_q = s.execute("mesh.quality", &json!({})).unwrap();
        assert!(qp_q["collapsed_wedges"].as_u64().unwrap() > 0, "{qp_q}");
        assert_eq!(qp_q["invalid"]["count"].as_u64().unwrap(), 0, "{qp_q}");
        assert_eq!(qp_q["undetermined"]["count"].as_u64().unwrap(), 0, "{qp_q}");
    }

    #[test]
    fn converts_inches_to_si_and_supports_undo() {
        let mut s = Session::default();
        s.execute("model.units", &json!({"system": "in-lbf-s-psi"})).unwrap();
        let res = s.execute("mesh.crack", &json!({"template": "plate_surface", "a": 0.4, "c": 1.0, "t": 1.0, "width": 4.0, "height": 4.0})).unwrap();
        assert!((res["a_over_t"].as_f64().unwrap() - 0.4).abs() < 1e-12);
        assert!(!s.model.nodes().is_empty());
        s.execute("edit.undo", &json!({})).unwrap();
        assert_eq!(s.model.nodes().len(), 0);
        assert_eq!(s.model.elements().len(), 0);
    }

    #[test]
    fn refuses_non_canonical_user_sets_and_hostile_params_never_panic() {
        let mut s = Session::default();
        s.execute("mesh.crack", &json!({"template": "plate_surface", "a": 10.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0})).unwrap();
        s.model.add_set("user_custom", Set { nodes: vec![1], ..Set::default() }).unwrap();

        let err = s
            .execute("mesh.crack", &json!({"template": "plate_surface", "a": 10.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0}))
            .unwrap_err();
        assert!(err.to_string().contains("user_custom"), "{err}");

        // Hostile parameters never panic and leave model intact.
        let prev_elems = s.model.elements().len();
        for bad in [
            json!({"template": "plate_surface", "a": 24.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0}),
            json!({"template": "plate_surface", "a": -1.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0}),
            json!({"template": "plate_surface", "a": 10.0, "c": 25.0, "t": 25.0, "width": 100.0, "height": 100.0, "n_sectors": 7}),
            json!({"template": "bogus", "a": 10.0, "t": 25.0}),
        ] {
            assert!(s.execute("mesh.crack", &bad).is_err());
        }
        assert_eq!(s.model.elements().len(), prev_elems);
    }
}
