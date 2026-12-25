//! Custom sub-renderer for Wave B `solve.static` and `solve.nonlinear` options.
//!
//! Keeps standard solve fields rendered by [`crate::form::show`] from `forms.rs` while adding:
//! - backend and procedure gating (`CoupledTemperatureDisplacement` disables `heat_step` /
//!   `heat_frames`; `warp3d` and `solve.nonlinear` disable `split_primary_secondary`; `warp3d`
//!   disables `skip_step0_equilibrium`);
//! - mutually exclusive `heat_frames` mode selector (`All`, `Every Nth`, `Specific indices`);
//! - progressive disclosure of `primary_override_bcs`, `thermal_as_primary`, and
//!   `secondary_override_loads` under `split_primary_secondary`, with an inline
//!   auto-`interaction_integral` notice.

use egui::Ui;
use fieldcraft_engine::schema::{Collection, Field};
use fieldcraft_model::{BoundaryCondition, Load, Model, Procedure};
use serde_json::{Map, Value, json};
use solidcraft_ui_kit::BackingTooltipExt as _;

use crate::fields;
use crate::form::{self, Context, Outcome};
use crate::theme::Tokens;

/// Wave B parameter keys owned by [`show`] and filtered out of [`crate::form::show`].
pub(crate) const WAVE_B_KEYS: &[&str] = &[
    "heat_step",
    "heat_frames",
    "crack_face_convection",
    "split_primary_secondary",
    "primary_override_bcs",
    "thermal_as_primary",
    "secondary_override_loads",
    "skip_step0_equilibrium",
];

/// Return `all` with [`WAVE_B_KEYS`] removed so standard fields stay owned by [`crate::form::show`].
pub(crate) fn filtered_fields(all: &'static [Field]) -> Vec<Field> {
    all.iter().filter(|f| !WAVE_B_KEYS.contains(&f.key)).copied().collect()
}

/// Active mode for the mutually exclusive `heat_frames` selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HeatFramesMode {
    All,
    Stride,
    Indices,
}

impl HeatFramesMode {
    fn from_params(params: &Map<String, Value>) -> Self {
        let Some(obj) = params.get("heat_frames").and_then(Value::as_object) else {
            return Self::All;
        };
        if obj.contains_key("indices") {
            Self::Indices
        } else if obj.contains_key("stride") {
            Self::Stride
        } else {
            Self::All
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Stride => "Every Nth",
            Self::Indices => "Specific indices",
        }
    }
}

fn target_procedure<'a>(spec_id: &str, model: &'a Model, params: &Map<String, Value>) -> Option<&'a Procedure> {
    if let Some(name) = params.get("step").and_then(Value::as_str).filter(|s| !s.is_empty()) {
        return model.step(name).map(|s| &s.procedure);
    }
    let mut matches = model.steps().iter().filter(|s| match spec_id {
        "solve.nonlinear" => matches!(s.procedure, Procedure::NonlinearStatic(_)),
        _ => matches!(s.procedure, Procedure::Static {} | Procedure::CoupledTemperatureDisplacement {}),
    });
    let first = matches.next()?;
    if matches.next().is_some() { None } else { Some(&first.procedure) }
}

fn parse_indices(text: &str) -> Result<Vec<u64>, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Enter one or more comma-separated frame indices (0, 2, 5).".into());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return Err("Remove empty entries between commas.".into());
        }
        let idx = tok.parse::<u64>().map_err(|_| format!("`{tok}` is not a valid non-negative integer."))?;
        out.push(idx);
    }
    Ok(out)
}

fn format_indices(params: &Map<String, Value>) -> String {
    params
        .get("heat_frames")
        .and_then(|v| v.get("indices"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_u64).map(|n| n.to_string()).collect::<Vec<_>>().join(", "))
        .unwrap_or_default()
}

/// Draw Wave B solve options against `params`, enforcing backend/procedure gating and mutual
/// exclusion on `heat_frames`.
pub(crate) fn show(
    ui: &mut Ui,
    t: &Tokens,
    cx: &Context,
    spec_id: &str,
    all_fields: &[Field],
    model: &Model,
    params: &mut Map<String, Value>,
) -> Outcome {
    let mut out = Outcome::default();
    let label_width = form::label_column(ui, all_fields, cx.units, ui.available_width());
    let style = form::style(t, label_width);

    let proc = target_procedure(spec_id, model, params);
    let is_coupled = matches!(proc, Some(Procedure::CoupledTemperatureDisplacement {}));
    let is_nonlinear = spec_id == "solve.nonlinear" || matches!(proc, Some(Procedure::NonlinearStatic(_)));
    let backend = params.get("backend").and_then(Value::as_str).unwrap_or("native");
    let is_warp3d = backend == "warp3d";

    let heat_disabled_tip = "CoupledTemperatureDisplacement computes its own temperature field; omit heat_step and heat_frames.";

    // 1. `heat_step` picker.
    let heat_steps: Vec<String> =
        model.steps().iter().filter(|s| matches!(s.procedure, Procedure::HeatTransfer { .. })).map(|s| s.name.clone()).collect();
    let current_heat = params.get("heat_step").and_then(Value::as_str).unwrap_or("");
    let selected_heat_label = if current_heat.is_empty() { "Default (only heat step)" } else { current_heat };
    let mut heat_options: Vec<&str> = Vec::with_capacity(heat_steps.len() + 1);
    heat_options.push("Default (only heat step)");
    for s in &heat_steps {
        heat_options.push(s.as_str());
    }
    let heat_id = form::widget_id(cx.salt, "wave_b_heat_step");
    let heat_picked = fields::row(ui, &style, "Heat step", false, "Heat-transfer step whose cached frames drive the thermal fracture load.", |ui| {
        let mut picked = None;
        ui.add_enabled_ui(!is_coupled, |ui| {
            picked = fields::combo(ui, heat_id, selected_heat_label, &heat_options, ui.available_width().max(48.0));
        })
        .response
        .on_disabled_hover_text(heat_disabled_tip);
        picked
    });
    if let Some(i) = heat_picked {
        if i == 0 {
            params.remove("heat_step");
        } else if let Some(name) = heat_steps.get(i - 1) {
            params.insert("heat_step".into(), Value::String(name.clone()));
        }
        out.changed = true;
        out.touched.push("heat_step".into());
    }
    if let Some(name) = params.get("heat_step").and_then(Value::as_str).filter(|s| !s.is_empty())
        && model.step(name).is_some_and(|s| matches!(s.procedure, Procedure::CoupledTemperatureDisplacement {}))
    {
        fields::note(ui, &style, "Selected heat_step is CoupledTemperatureDisplacement; choose a HeatTransfer step.", style.error);
        out.invalid += 1;
    }

    // 2. Mutually exclusive `heat_frames` mode selector.
    let mode_id = form::widget_id(cx.salt, "wave_b_heat_frames_mode");
    let stride_id = form::widget_id(cx.salt, "wave_b_heat_stride");
    let idx_id = form::widget_id(cx.salt, "wave_b_heat_indices");
    let mut mode = ui.data(|d| d.get_temp::<HeatFramesMode>(mode_id)).unwrap_or_else(|| HeatFramesMode::from_params(params));
    let next_mode = fields::row(ui, &style, "Heat frames", false, "Choose all heat frames, every Nth frame, or specific zero-based indices.", |ui| {
        let mut chosen = mode;
        ui.add_enabled_ui(!is_coupled, |ui| {
            ui.horizontal(|ui| {
                for opt in [HeatFramesMode::All, HeatFramesMode::Stride, HeatFramesMode::Indices] {
                    if ui.selectable_label(mode == opt, opt.label()).clicked() {
                        chosen = opt;
                    }
                }
            });
        })
        .response
        .on_disabled_hover_text(heat_disabled_tip);
        chosen
    });
    if next_mode != mode {
        mode = next_mode;
        ui.data_mut(|d| {
            d.insert_temp(mode_id, mode);
            d.remove::<String>(stride_id);
            d.remove::<String>(idx_id);
        });
        match mode {
            HeatFramesMode::All => {
                params.remove("heat_frames");
            }
            HeatFramesMode::Stride => {
                params.insert("heat_frames".into(), json!({"stride": 2}));
            }
            HeatFramesMode::Indices => {
                params.insert("heat_frames".into(), json!({"indices": [0]}));
            }
        }
        out.changed = true;
        out.touched.push("heat_frames".into());
    } else {
        ui.data_mut(|d| d.insert_temp(mode_id, mode));
    }

    if !is_coupled {
        match mode {
            HeatFramesMode::All => {}
            HeatFramesMode::Stride => {
                let mut draft = ui.data(|d| d.get_temp::<String>(stride_id)).unwrap_or_else(|| {
                    params.get("heat_frames").and_then(|v| v.get("stride")).and_then(Value::as_u64).map_or_else(|| "2".to_string(), |n| n.to_string())
                });
                let invalid_msg = draft
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .map_or_else(|| Some("Stride must be an integer >= 1.".to_string()), |_| None);
                let resp = fields::row(ui, &style, "Every Nth", false, "Take every Nth heat frame (the final frame is always included).", |ui| {
                    fields::checked_text(ui, stride_id, &mut draft, "2", invalid_msg.is_some(), ui.available_width().max(48.0))
                });
                ui.data_mut(|d| d.insert_temp(stride_id, draft.clone()));
                if let Some(msg) = invalid_msg {
                    fields::note(ui, &style, &msg, style.error);
                    out.invalid += 1;
                } else if resp.changed()
                    && let Ok(n) = draft.trim().parse::<u64>()
                {
                    params.insert("heat_frames".into(), json!({"stride": n}));
                    out.changed = true;
                    out.touched.push("heat_frames".into());
                }
            }
            HeatFramesMode::Indices => {
                let mut draft = ui.data(|d| d.get_temp::<String>(idx_id)).unwrap_or_else(|| format_indices(params));
                let parsed = parse_indices(&draft);
                let bad = parsed.is_err();
                let resp = fields::row(ui, &style, "Frame indices", false, "Comma-separated zero-based heat frame indices (e.g. 0, 2, 5).", |ui| {
                    fields::checked_text(ui, idx_id, &mut draft, "0, 2, 5", bad, ui.available_width().max(48.0))
                });
                ui.data_mut(|d| d.insert_temp(idx_id, draft));
                match parsed {
                    Ok(indices) => {
                        if resp.changed() {
                            params.insert("heat_frames".into(), json!({"indices": indices}));
                            out.changed = true;
                            out.touched.push("heat_frames".into());
                        }
                    }
                    Err(msg) => {
                        fields::note(ui, &style, &msg, style.error);
                        out.invalid += 1;
                    }
                }
            }
        }
    } else if params.contains_key("heat_frames") || params.contains_key("heat_step") {
        fields::note(ui, &style, heat_disabled_tip, style.error);
        out.invalid += 1;
    }

    // 3. `crack_face_convection`.
    let mut cfc = params.get("crack_face_convection").and_then(Value::as_bool).unwrap_or(false);
    let cfc_resp = fields::row(ui, &style, "Crack-face convection", false, "Apply the step's convection loads on crack faces.", |ui| {
        ui.checkbox(&mut cfc, "Include convection on crack faces")
    });
    if cfc_resp.changed() {
        if cfc {
            params.insert("crack_face_convection".into(), Value::Bool(true));
        } else {
            params.remove("crack_face_convection");
        }
        out.changed = true;
        out.touched.push("crack_face_convection".into());
    }

    // 4. `split_primary_secondary` (native linear `Static` / `CoupledTemperatureDisplacement` only).
    let split_enabled = !is_nonlinear && !is_warp3d;
    let split_disabled_tip = if is_nonlinear {
        "split_primary_secondary is only supported on linear Static and CoupledTemperatureDisplacement steps (solve.static)."
    } else {
        "split_primary_secondary is only supported on the native solver backend."
    };
    let mut split = params.get("split_primary_secondary").and_then(Value::as_bool).unwrap_or(false);
    let split_resp =
        fields::row(ui, &style, "Split primary/secondary", false, "Dual-RHS separation of primary and secondary/residual loads.", |ui| {
            ui.add_enabled(split_enabled, egui::Checkbox::new(&mut split, "Enable primary/secondary split"))
                .on_disabled_hover_text(split_disabled_tip)
        });
    if split_resp.changed() {
        if split {
            params.insert("split_primary_secondary".into(), Value::Bool(true));
        } else {
            params.remove("split_primary_secondary");
            params.remove("primary_override_bcs");
            params.remove("thermal_as_primary");
            params.remove("secondary_override_loads");
        }
        out.changed = true;
        out.touched.push("split_primary_secondary".into());
    }
    if split && !split_enabled {
        fields::note(ui, &style, split_disabled_tip, style.error);
        out.invalid += 1;
    } else if split {
        fields::note(ui, &style, "Split mode automatically uses the interaction integral for K/J separation.", style.dim);

        // Progressive disclosure: `primary_override_bcs`.
        let mut selected_bcs: Vec<String> = params
            .get("primary_override_bcs")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        let all_bcs = (cx.names)(Collection::BoundaryCondition);
        let disp_bcs: Vec<String> =
            all_bcs.into_iter().filter(|n| matches!(model.boundary_condition(n), Some(BoundaryCondition::Displacement { .. }))).collect();
        if !disp_bcs.is_empty() {
            let mut bcs_changed = false;
            fields::row(
                ui,
                &style,
                "Primary override BCs",
                false,
                "Prescribed Displacement BCs treated as primary loads instead of secondary in split mode.",
                |ui| {
                    ui.vertical(|ui| {
                        for bc in &disp_bcs {
                            let mut checked = selected_bcs.contains(bc);
                            if ui.checkbox(&mut checked, bc.as_str()).changed() {
                                if checked {
                                    selected_bcs.push(bc.clone());
                                } else {
                                    selected_bcs.retain(|n| n != bc);
                                }
                                bcs_changed = true;
                            }
                        }
                    });
                },
            );
            if bcs_changed {
                if selected_bcs.is_empty() {
                    params.remove("primary_override_bcs");
                } else {
                    params.insert("primary_override_bcs".into(), json!(selected_bcs));
                }
                out.changed = true;
                out.touched.push("primary_override_bcs".into());
            }
        }

        // Progressive disclosure: `thermal_as_primary`.
        let mut thermal_primary = params.get("thermal_as_primary").and_then(Value::as_bool).unwrap_or(false);
        let tp_resp =
            fields::row(ui, &style, "Thermal as primary", false, "Treat thermal strain loads as primary instead of secondary in split mode.", |ui| {
                ui.checkbox(&mut thermal_primary, "Promote thermal strain to primary")
            });
        if tp_resp.changed() {
            if thermal_primary {
                params.insert("thermal_as_primary".into(), Value::Bool(true));
            } else {
                params.remove("thermal_as_primary");
            }
            out.changed = true;
            out.touched.push("thermal_as_primary".into());
        }

        // Progressive disclosure: `secondary_override_loads` (mechanical loads routed to secondary, API 579-1 §9.3.4.3).
        let mut selected_loads: Vec<String> = params
            .get("secondary_override_loads")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect())
            .unwrap_or_default();
        // Only loads active in the selected step are valid; with no (resolvable) step selected, offer all mechanical loads.
        let target_step_loads = params.get("step").and_then(Value::as_str).and_then(|name| model.step(name)).map(|s| &s.loads);
        let mechanical_loads: Vec<String> = (cx.names)(Collection::Load)
            .into_iter()
            .filter(|n| target_step_loads.is_none_or(|loads| loads.contains(n)))
            .filter(|n| {
                matches!(
                    model.load(n),
                    Some(
                        Load::Force { .. }
                            | Load::Moment { .. }
                            | Load::Traction { .. }
                            | Load::Pressure { .. }
                            | Load::Gravity { .. }
                            | Load::BodyForce { .. }
                            | Load::Centrifugal { .. }
                            | Load::PipePressure { .. }
                            | Load::HydrostaticPressure { .. }
                            | Load::BearingLoad { .. }
                            | Load::RemoteLoad { .. }
                    )
                )
            })
            .collect();
        if !mechanical_loads.is_empty() {
            let mut loads_changed = false;
            fields::row(
                ui,
                &style,
                "Secondary override loads",
                false,
                "Mechanical loads treated as secondary instead of primary in split mode (API 579-1 §9.3.4.3).",
                |ui| {
                    ui.vertical(|ui| {
                        for load in &mechanical_loads {
                            let mut checked = selected_loads.contains(load);
                            if ui.checkbox(&mut checked, load.as_str()).changed() {
                                if checked {
                                    selected_loads.push(load.clone());
                                } else {
                                    selected_loads.retain(|n| n != load);
                                }
                                loads_changed = true;
                            }
                        }
                    });
                },
            );
            if loads_changed {
                if selected_loads.is_empty() {
                    params.remove("secondary_override_loads");
                } else {
                    params.insert("secondary_override_loads".into(), json!(selected_loads));
                }
                out.changed = true;
                out.touched.push("secondary_override_loads".into());
            }
        }
    }

    // 5. `skip_step0_equilibrium` (`solve.nonlinear`, native backend only).
    if spec_id == "solve.nonlinear" {
        let skip_tip = "skip_step0_equilibrium is only supported on the native solver backend.";
        let mut skip = params.get("skip_step0_equilibrium").and_then(Value::as_bool).unwrap_or(false);
        let resp = fields::row(
            ui,
            &style,
            "Skip Step-0 equilibrium",
            false,
            "Opt out of automatic Step-0 equilibrium for pre-equilibrated InitialField::Stress.",
            |ui| {
                ui.add_enabled(!is_warp3d, egui::Checkbox::new(&mut skip, "Skip automatic Step-0 equilibrium"))
                    .backing_on_hover_text("Only use when InitialField::Stress is already in equilibrium.")
                    .on_disabled_hover_text(skip_tip)
            },
        );
        if resp.changed() {
            if skip {
                params.insert("skip_step0_equilibrium".into(), Value::Bool(true));
            } else {
                params.remove("skip_step0_equilibrium");
            }
            out.changed = true;
            out.touched.push("skip_step0_equilibrium".into());
        }
        if skip && is_warp3d {
            fields::note(ui, &style, skip_tip, style.error);
            out.invalid += 1;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command_form(id: &str) -> &'static [Field] {
        fieldcraft_engine::commands().iter().find(|c| c.id == id).and_then(|c| c.form).unwrap()
    }

    #[test]
    fn filtered_fields_remove_wave_b_keys_only() {
        let static_keys: Vec<&str> = filtered_fields(command_form("solve.static")).into_iter().map(|f| f.key).collect();
        for key in WAVE_B_KEYS {
            assert!(!static_keys.contains(key), "{key} should be filtered");
        }
        assert!(static_keys.contains(&"step"));
        assert!(static_keys.contains(&"crack_front"));

        let nl_keys: Vec<&str> = filtered_fields(command_form("solve.nonlinear")).into_iter().map(|f| f.key).collect();
        for key in WAVE_B_KEYS {
            assert!(!nl_keys.contains(key), "{key} should be filtered");
        }
        assert!(nl_keys.contains(&"max_newton_iterations"));
    }

    #[test]
    fn parse_indices_handles_valid_and_invalid_lists() {
        assert_eq!(parse_indices("0, 2, 5").unwrap(), vec![0, 2, 5]);
        assert_eq!(parse_indices("3").unwrap(), vec![3]);
        assert!(parse_indices("").is_err());
        assert!(parse_indices("0,,2").is_err());
        assert!(parse_indices("0, -1").is_err());
    }

    #[test]
    fn headless_show_flags_coupled_heat_step_and_warp3d_split_as_invalid() {
        let mut model = fieldcraft_engine::Session::default().model;
        model.add_step(fieldcraft_model::Step::new("Coupled", Procedure::CoupledTemperatureDisplacement {}), None).unwrap();
        let mut params = Map::new();
        params.insert("step".into(), json!("Coupled"));
        params.insert("heat_step".into(), json!("Heat"));
        params.insert("backend".into(), json!("warp3d"));
        params.insert("split_primary_secondary".into(), json!(true));

        let ctx = egui::Context::default();
        let units = fieldcraft_model::DisplaySystem::new(fieldcraft_model::units::Preset::MKgS);
        let names = |_: Collection| Vec::new();
        let touched = std::collections::BTreeSet::new();
        let fcx = Context {
            units: &units,
            names: &names,
            salt: egui::Id::unique("test_wave_b_opts"),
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
        let mut invalid = 0usize;
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| {
            invalid = show(ui, &t, &fcx, "solve.static", command_form("solve.static"), &model, &mut params).invalid;
        });
        out.textures_delta.clear();
        assert_eq!(invalid, 2);
    }
}
