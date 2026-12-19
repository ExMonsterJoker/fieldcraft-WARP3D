//! Non-standard interaction helper for `model.initial_field.weld_residual` (API 579-1 Annex 9D).
//!
//! Standard fields are rendered by [`crate::form::show`] from the single schema source of truth in
//! `fieldcraft_engine::cmd::forms::INITIAL_FIELD_WELD_RESIDUAL`. This module filters the schema
//! slice by `joint_type` and draws the interactions that the flat generic form cannot express:
//! - `weld_side` choices scoped to `joint_type` (pipe vs plate), resetting incompatible values;
//! - `heat_input` restricted to `pipe_girth` with explicit raw `J/m` units (handled via filtering);
//! - `heat_treatment` disabling `pwht` with an inline warning when `material == "austenitic"`;
//! - inline normalized orthogonality check for `plate_butt` (`weld_dir` vs `through_thickness_dir`)
//!   and non-parallelism check for `pipe_seam` (`seam_dir` vs `axis_dir`).

use egui::Ui;
use fieldcraft_engine::schema::Field;
use serde_json::{Map, Value};
use solidcraft_ui_kit::BackingTooltipExt as _;

use crate::fields;
use crate::form::{self, Context, Outcome};
use crate::theme::Tokens;

/// Keys rendered directly by [`show`] instead of [`crate::form::show`].
pub(crate) const CUSTOM_KEYS: &[&str] = &["weld_side", "heat_treatment"];

/// Valid `weld_side` options `(value, label)` for a given `joint_type`.
pub(crate) fn weld_side_options(joint_type: &str) -> &'static [(&'static str, &'static str)] {
    match joint_type {
        "pipe_girth" | "pipe_seam" => &[("x0_at_inner", "Inner surface (pipe)"), ("x0_at_outer", "Outer surface (pipe)")],
        "plate_butt" => &[("x0_at_bottom", "Bottom surface (plate)"), ("x0_at_top", "Top surface (plate)")],
        _ => &[
            ("x0_at_inner", "Inner surface (pipe)"),
            ("x0_at_outer", "Outer surface (pipe)"),
            ("x0_at_bottom", "Bottom surface (plate)"),
            ("x0_at_top", "Top surface (plate)"),
        ],
    }
}

/// Joint-specific parameter keys that are only valid for a subset of `joint_type` values.
const JOINT_SPECIFIC_KEYS: &[&str] =
    &["inner_radius", "axis_origin", "axis_dir", "weld_plane_offset", "heat_input", "seam_dir", "origin", "weld_dir", "through_thickness_dir"];

fn field_applies_to_joint(key: &str, joint: &str) -> bool {
    match key {
        "inner_radius" | "axis_origin" | "axis_dir" => matches!(joint, "pipe_girth" | "pipe_seam"),
        "weld_plane_offset" | "heat_input" => joint == "pipe_girth",
        "seam_dir" => joint == "pipe_seam",
        "origin" | "weld_dir" | "through_thickness_dir" => joint == "plate_butt",
        _ => true,
    }
}

/// Filter `INITIAL_FIELD_WELD_RESIDUAL` to the standard fields applicable to the current
/// `joint_type`, omitting [`CUSTOM_KEYS`] that [`show`] draws itself.
pub(crate) fn filtered_fields(all: &'static [Field], params: &Map<String, Value>) -> Vec<Field> {
    let joint = params.get("joint_type").and_then(Value::as_str).unwrap_or("");
    all.iter().filter(|f| !CUSTOM_KEYS.contains(&f.key) && field_applies_to_joint(f.key, joint)).copied().collect()
}

/// Remove joint-specific keys that do not apply to the active `joint_type`.
/// Leaves `params` untouched when `joint_type` is absent or unknown.
pub(crate) fn prune_inactive_joint_keys(params: &mut Map<String, Value>) -> Vec<&'static str> {
    let joint = match params.get("joint_type").and_then(Value::as_str) {
        Some("pipe_girth") => "pipe_girth",
        Some("pipe_seam") => "pipe_seam",
        Some("plate_butt") => "plate_butt",
        _ => return Vec::new(),
    };
    let mut removed = Vec::new();
    for &key in JOINT_SPECIFIC_KEYS {
        if !field_applies_to_joint(key, joint) && params.remove(key).is_some() {
            removed.push(key);
        }
    }
    removed
}

/// Reset `weld_side` if it is incompatible with `joint_type`. Returns `true` if `params` changed.
pub(crate) fn reconcile_weld_side(params: &mut Map<String, Value>) -> bool {
    let joint = params.get("joint_type").and_then(Value::as_str).unwrap_or("");
    if !matches!(joint, "pipe_girth" | "pipe_seam" | "plate_butt") {
        return false;
    }
    let allowed = weld_side_options(joint);
    let current = params.get("weld_side").and_then(Value::as_str);
    if current.is_some_and(|c| allowed.iter().any(|(v, _)| *v == c)) {
        return false;
    }
    if let Some((default_val, _)) = allowed.first() {
        params.insert("weld_side".into(), Value::String((*default_val).to_string()));
        true
    } else {
        false
    }
}

fn read_vec3(params: &Map<String, Value>, key: &str) -> Option<[f64; 3]> {
    let arr = params.get(key)?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    let x = arr.first()?.as_f64()?;
    let y = arr.get(1)?.as_f64()?;
    let z = arr.get(2)?.as_f64()?;
    if x.is_finite() && y.is_finite() && z.is_finite() { Some([x, y, z]) } else { None }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Validate `weld_dir` / `through_thickness_dir` orthogonality (plate butt) or `seam_dir` /
/// `axis_dir` non-parallelism (pipe seam). Returns an inline error message when invalid.
pub(crate) fn validate_vectors(params: &Map<String, Value>) -> Option<String> {
    const MIN_NORM: f64 = 1.0e-12;
    const MAX_ORTHO_DOT: f64 = 1.0e-6;
    match params.get("joint_type").and_then(Value::as_str).unwrap_or("") {
        "plate_butt" => {
            let weld = read_vec3(params, "weld_dir")?;
            let through = read_vec3(params, "through_thickness_dir")?;
            let nw = norm(weld);
            if nw <= MIN_NORM {
                return Some("weld_dir must be non-zero (norm > 1e-12).".into());
            }
            let nt = norm(through);
            if nt <= MIN_NORM {
                return Some("through_thickness_dir must be non-zero (norm > 1e-12).".into());
            }
            let ep = [weld[0] / nw, weld[1] / nw, weld[2] / nw];
            let ex = [through[0] / nt, through[1] / nt, through[2] / nt];
            let d = dot(ep, ex).abs();
            if d > MAX_ORTHO_DOT {
                return Some(format!("weld_dir and through_thickness_dir must be orthogonal (|dot| = {d:.3e} > 1e-6)."));
            }
            None
        }
        "pipe_seam" => {
            let axis = read_vec3(params, "axis_dir")?;
            let seam = read_vec3(params, "seam_dir")?;
            let na = norm(axis);
            if na <= MIN_NORM {
                return Some("axis_dir must be non-zero (norm > 1e-12).".into());
            }
            let ns = norm(seam);
            if ns <= MIN_NORM {
                return Some("seam_dir must be non-zero (norm > 1e-12).".into());
            }
            let a = [axis[0] / na, axis[1] / na, axis[2] / na];
            let proj = dot(seam, a);
            let perp = [seam[0] - proj * a[0], seam[1] - proj * a[1], seam[2] - proj * a[2]];
            if norm(perp) <= MIN_NORM {
                return Some("seam_dir must not be parallel to axis_dir.".into());
            }
            None
        }
        _ => None,
    }
}

/// Draw the non-standard Annex 9D weld residual stress interactions against `params`.
pub(crate) fn show(ui: &mut Ui, t: &Tokens, cx: &Context, all_fields: &[Field], params: &mut Map<String, Value>) -> Outcome {
    let mut out = Outcome::default();
    for key in prune_inactive_joint_keys(params) {
        out.changed = true;
        out.touched.push(key.into());
    }
    if reconcile_weld_side(params) {
        out.changed = true;
        out.touched.push("weld_side".into());
    }
    if params.get("heat_treatment").and_then(Value::as_str).is_none_or(str::is_empty) {
        params.insert("heat_treatment".into(), Value::String("as_welded".into()));
        out.changed = true;
        out.touched.push("heat_treatment".into());
    }

    let label_width = form::label_column(ui, all_fields, cx.units, ui.available_width());
    let style = form::style(t, label_width);
    let is_pipe_girth = params.get("joint_type").and_then(Value::as_str) == Some("pipe_girth");
    let is_austenitic = params.get("material").and_then(Value::as_str) == Some("austenitic");

    // Scoped `weld_side` selector.
    let side_opts = weld_side_options(params.get("joint_type").and_then(Value::as_str).unwrap_or(""));
    let side_labels: Vec<&str> = side_opts.iter().map(|(_, l)| *l).collect();
    let selected_side_label = {
        let cur_side = params.get("weld_side").and_then(Value::as_str).unwrap_or("");
        side_opts.iter().find(|(v, _)| *v == cur_side).map(|(_, l)| *l).unwrap_or("Choose…")
    };
    let side_help = "The surface where the through-wall coordinate x equals zero (scoped by joint type).";
    let side_id = form::widget_id(cx.salt, "weld_side");
    let side_picked = fields::row(ui, &style, "x=0 reference surface", true, side_help, |ui| {
        fields::combo(ui, side_id, selected_side_label, &side_labels, ui.available_width().max(48.0))
    });
    if let Some((val, _)) = side_picked.and_then(|i| side_opts.get(i)) {
        params.insert("weld_side".into(), Value::String((*val).to_string()));
        out.changed = true;
        out.touched.push("weld_side".into());
    }

    // `heat_treatment` selector with `pwht` disabled for austenitic stainless steel.
    let is_pwht = params.get("heat_treatment").and_then(Value::as_str) == Some("pwht");
    let ht_label = if is_pwht { "PWHT (ferritic only)" } else { "As-welded" };
    let ht_id = form::widget_id(cx.salt, "heat_treatment");
    let mut picked_ht: Option<&'static str> = None;
    fields::row(ui, &style, "Heat treatment", true, "As-welded or post-weld heat treated condition.", |ui| {
        let w = ui.available_width().max(48.0);
        solidcraft_ui_kit::bounded_dropdown_menu(ui, ht_id, ht_label, w, |ui| {
            if ui.selectable_label(!is_pwht, "As-welded").clicked() {
                picked_ht = Some("as_welded");
            }
            let pwht = ui
                .add_enabled(!is_austenitic, egui::Button::selectable(is_pwht, "PWHT (ferritic only)"))
                .backing_on_hover_text("API 579-1 Annex 9D defines PWHT residual-stress credit for ferritic steel only.");
            if pwht.clicked() {
                picked_ht = Some("pwht");
            }
        });
    });
    if let Some(val) = picked_ht {
        params.insert("heat_treatment".into(), Value::String(val.to_string()));
        out.changed = true;
        out.touched.push("heat_treatment".into());
    }
    if is_austenitic && params.get("heat_treatment").and_then(Value::as_str) == Some("pwht") {
        fields::note(ui, &style, "PWHT is not supported for austenitic stainless steel; switch to As-welded or Ferritic steel.", style.error);
        out.invalid += 1;
    } else if is_austenitic {
        fields::note(ui, &style, "PWHT is disabled for austenitic stainless steel (Annex 9D ferritic only).", style.dim);
    }

    // Inline vector orthogonality / non-parallelism validation.
    if let Some(msg) = validate_vectors(params) {
        fields::note(ui, &style, &msg, style.error);
        out.invalid += 1;
    }

    // Explicit reminder when pipe girth heat input is visible.
    if is_pipe_girth {
        fields::note(ui, &style, "Explicit heat input is entered in raw J/m (not unit-converted).", style.dim);
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weld_form() -> &'static [Field] {
        fieldcraft_engine::commands().iter().find(|c| c.id == "model.initial_field.weld_residual").and_then(|c| c.form).unwrap()
    }

    #[test]
    fn filtered_fields_scope_joint_specific_inputs_and_heat_input() {
        let form = weld_form();
        let mut p = Map::new();
        p.insert("joint_type".into(), json!("pipe_girth"));
        let girth_keys: Vec<&str> = filtered_fields(form, &p).into_iter().map(|f| f.key).collect();
        assert!(girth_keys.contains(&"heat_input"));
        assert!(girth_keys.contains(&"weld_plane_offset"));
        assert!(!girth_keys.contains(&"seam_dir"));
        assert!(!girth_keys.contains(&"weld_dir"));
        assert!(!girth_keys.contains(&"weld_side"));
        assert!(!girth_keys.contains(&"heat_treatment"));

        p.insert("joint_type".into(), json!("pipe_seam"));
        let seam_keys: Vec<&str> = filtered_fields(form, &p).into_iter().map(|f| f.key).collect();
        assert!(seam_keys.contains(&"seam_dir"));
        assert!(!seam_keys.contains(&"heat_input"));
        assert!(!seam_keys.contains(&"weld_plane_offset"));
        assert!(!seam_keys.contains(&"weld_dir"));

        p.insert("joint_type".into(), json!("plate_butt"));
        let plate_keys: Vec<&str> = filtered_fields(form, &p).into_iter().map(|f| f.key).collect();
        assert!(plate_keys.contains(&"weld_dir"));
        assert!(plate_keys.contains(&"through_thickness_dir"));
        assert!(!plate_keys.contains(&"heat_input"));
        assert!(!plate_keys.contains(&"inner_radius"));
    }

    #[test]
    fn reconcile_weld_side_resets_incompatible_choice_on_joint_switch() {
        let mut p = Map::new();
        p.insert("joint_type".into(), json!("plate_butt"));
        p.insert("weld_side".into(), json!("x0_at_inner"));
        assert!(reconcile_weld_side(&mut p));
        assert_eq!(p.get("weld_side"), Some(&json!("x0_at_bottom")));
        assert!(!reconcile_weld_side(&mut p));

        p.insert("joint_type".into(), json!("pipe_seam"));
        assert!(reconcile_weld_side(&mut p));
        assert_eq!(p.get("weld_side"), Some(&json!("x0_at_inner")));
    }

    #[test]
    fn vector_validation_normalizes_and_checks_orthogonality_and_parallelism() {
        let mut plate = Map::new();
        plate.insert("joint_type".into(), json!("plate_butt"));
        plate.insert("weld_dir".into(), json!([2.0, 0.0, 0.0]));
        plate.insert("through_thickness_dir".into(), json!([0.0, 0.0, 5.0]));
        assert!(validate_vectors(&plate).is_none());

        plate.insert("through_thickness_dir".into(), json!([0.1, 0.0, 1.0]));
        assert!(validate_vectors(&plate).is_some_and(|m| m.contains("orthogonal")));

        plate.insert("weld_dir".into(), json!([0.0, 0.0, 0.0]));
        assert!(validate_vectors(&plate).is_some_and(|m| m.contains("non-zero")));

        let mut seam = Map::new();
        seam.insert("joint_type".into(), json!("pipe_seam"));
        seam.insert("axis_dir".into(), json!([0.0, 0.0, 3.0]));
        seam.insert("seam_dir".into(), json!([0.0, 0.0, -1.0]));
        assert!(validate_vectors(&seam).is_some_and(|m| m.contains("parallel")));

        seam.insert("seam_dir".into(), json!([1.0, 0.0, 0.5]));
        assert!(validate_vectors(&seam).is_none());
    }

    #[test]
    fn prune_inactive_joint_keys_removes_hidden_fields_for_new_joint() {
        let mut p = Map::new();
        p.insert("joint_type".into(), json!("pipe_girth"));
        p.insert("heat_input".into(), json!({"mode": "explicit", "j_per_m": 1.2e6}));
        p.insert("weld_plane_offset".into(), json!(0.1));
        p.insert("inner_radius".into(), json!(0.2));
        p.insert("axis_origin".into(), json!([0.0, 0.0, 0.0]));
        p.insert("axis_dir".into(), json!([0.0, 0.0, 1.0]));
        p.insert("seam_dir".into(), json!([1.0, 0.0, 0.0]));
        p.insert("origin".into(), json!([0.0, 0.0, 0.0]));
        p.insert("weld_dir".into(), json!([1.0, 0.0, 0.0]));
        p.insert("through_thickness_dir".into(), json!([0.0, 0.0, 1.0]));

        p.insert("joint_type".into(), json!("plate_butt"));
        let removed = prune_inactive_joint_keys(&mut p);
        for key in ["inner_radius", "axis_origin", "axis_dir", "weld_plane_offset", "heat_input", "seam_dir"] {
            assert!(removed.contains(&key), "expected {key} to be pruned");
            assert!(!p.contains_key(key), "expected {key} to be absent from params");
        }
        for key in ["origin", "weld_dir", "through_thickness_dir"] {
            assert!(p.contains_key(key), "expected {key} to remain for plate_butt");
        }
        assert!(prune_inactive_joint_keys(&mut p).is_empty());
    }

    #[test]
    fn show_seeds_as_welded_heat_treatment_when_absent() {
        let ctx = egui::Context::default();
        let mut p = Map::new();
        p.insert("joint_type".into(), json!("pipe_girth"));
        p.insert("material".into(), json!("ferritic"));
        let units = fieldcraft_model::DisplaySystem::new(fieldcraft_model::units::Preset::MKgS);
        let names = |_: fieldcraft_engine::schema::Collection| Vec::new();
        let touched = std::collections::BTreeSet::new();
        let fcx = Context {
            units: &units,
            names: &names,
            salt: egui::Id::unique("test_weld_seed_ht"),
            touched: &touched,
            attempted: false,
            refused: None,
            problems: &[],
            picked: form::Picked::default(),
            selection: None,
            browse_path: None,
            allow_create: false,
            hidden: &[],
            chosen: &[],
        };
        let t = Tokens::dark();
        let mut out_changed = false;
        let mut out_touched = Vec::new();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let r = show(ui, &t, &fcx, weld_form(), &mut p);
            out_changed = r.changed;
            out_touched = r.touched;
        });
        out.textures_delta.clear();
        assert!(out_changed);
        assert!(out_touched.iter().any(|k| k == "heat_treatment"));
        assert_eq!(p.get("heat_treatment"), Some(&json!("as_welded")));
    }

    #[test]
    fn austenitic_pwht_marks_outcome_invalid_in_headless_frame() {
        let ctx = egui::Context::default();
        let mut p = Map::new();
        p.insert("joint_type".into(), json!("pipe_girth"));
        p.insert("material".into(), json!("austenitic"));
        p.insert("heat_treatment".into(), json!("pwht"));
        p.insert("weld_side".into(), json!("x0_at_inner"));
        let units = fieldcraft_model::DisplaySystem::new(fieldcraft_model::units::Preset::MKgS);
        let names = |_: fieldcraft_engine::schema::Collection| Vec::new();
        let touched = std::collections::BTreeSet::new();
        let fcx = Context {
            units: &units,
            names: &names,
            salt: egui::Id::unique("test_weld_residual"),
            touched: &touched,
            attempted: false,
            refused: None,
            problems: &[],
            picked: form::Picked::default(),
            selection: None,
            browse_path: None,
            allow_create: false,
            hidden: &[],
            chosen: &[],
        };
        let t = Tokens::dark();
        let mut out_invalid = 0usize;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            let out = show(ui, &t, &fcx, weld_form(), &mut p);
            out_invalid = out.invalid;
        });
        out.textures_delta.clear();
        assert_eq!(out_invalid, 1);
    }
}
