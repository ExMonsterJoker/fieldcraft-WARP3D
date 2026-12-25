//! Fork-owned Wave B fracture diagnostics strip consuming persisted `StepFractureHistory` metadata.

use egui::{Color32, RichText};
use fieldcraft_engine::results::Quantity;
use fieldcraft_model::DisplaySystem;
use serde::Deserialize;

use crate::ffs_panel::k_scale_and_unit;
use crate::results::number;
use crate::theme::Tokens;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Step0StatusView {
    Converged,
    AlreadyEquilibrated,
    Skipped,
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub(crate) struct Step0SummaryView {
    pub status: Step0StatusView,
    #[serde(default)]
    pub max_peeq: Option<f64>,
    #[serde(default)]
    pub residual_norm: Option<f64>,
    #[serde(default)]
    pub iterations: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct SplitProvenanceView {
    #[serde(default)]
    pub primary_override_bcs: Vec<String>,
    #[serde(default)]
    pub thermal_as_primary: bool,
    #[serde(default)]
    pub secondary_override_loads: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub(crate) struct SplitRingSampleView {
    pub ring: usize,
    pub k_i_primary: f64,
    pub k_i_secondary: f64,
    pub t_11_primary: f64,
    pub t_11_secondary: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DiagnosticsSnapshot {
    pub step0: Option<Step0SummaryView>,
    pub split_provenance: Option<SplitProvenanceView>,
    pub split_station: Option<(usize, String, Vec<SplitRingSampleView>)>,
}

fn step0_badge(summary: &Step0SummaryView, t: &Tokens) -> Option<(String, Color32)> {
    let mut details = Vec::new();
    if let Some(iters) = summary.iterations {
        details.push(format!("{iters} iter"));
    }
    if let Some(res) = summary.residual_norm
        && res.is_finite()
    {
        details.push(format!("‖r‖={}", number(res)));
    }
    if let Some(peeq) = summary.max_peeq
        && peeq.is_finite()
    {
        details.push(format!("max ε_p={}", number(peeq)));
    }
    let suffix = if details.is_empty() { String::new() } else { format!(" ({})", details.join(" · ")) };

    match summary.status {
        Step0StatusView::Converged => Some((format!("✔ Step-0 converged{suffix}"), t.ok)),
        Step0StatusView::AlreadyEquilibrated => Some((format!("✔ Already equilibrated{suffix}"), t.ok)),
        Step0StatusView::Skipped => Some((format!("⚠ Step-0 skipped{suffix}"), t.warm)),
        Step0StatusView::NotApplicable => None,
    }
}

/// Renders the compact Wave B diagnostics strip (Step-0 equilibrium status, primary/secondary
/// split provenance, and per-station split ring breakdown). Emits nothing and adds zero height
/// when no Wave B metadata is present.
pub(crate) fn draw(ui: &mut egui::Ui, snap: &DiagnosticsSnapshot, units: &DisplaySystem, t: &Tokens) {
    let step0_info = snap.step0.as_ref().and_then(|s| step0_badge(s, t));
    let prov = snap.split_provenance.as_ref();
    let split_station = snap.split_station.as_ref().filter(|(_, _, rings)| !rings.is_empty());

    if step0_info.is_none() && prov.is_none() && split_station.is_none() {
        return;
    }

    if step0_info.is_some() || prov.is_some() {
        ui.horizontal_wrapped(|ui| {
            if let Some((text, color)) = step0_info {
                ui.label(RichText::new(text).small().monospace().color(color));
            }
            if let Some(prov) = prov {
                let mut tags = Vec::new();
                if prov.thermal_as_primary {
                    tags.push("thermal_as_primary".to_string());
                }
                if !prov.primary_override_bcs.is_empty() {
                    tags.push(format!("primary BCs: {}", prov.primary_override_bcs.join(", ")));
                }
                if !prov.secondary_override_loads.is_empty() {
                    tags.push(format!("secondary loads: {}", prov.secondary_override_loads.join(", ")));
                }
                let label = if tags.is_empty() { "Split P/SR".to_string() } else { format!("Split P/SR ({})", tags.join(" · ")) };
                ui.label(RichText::new(label).small().color(t.text_dim));
            }
        });
    }

    if let Some((frame_idx, domain_id, rings)) = split_station {
        let (k_scale, k_unit) = k_scale_and_unit(units);
        let p_unit = units.symbol(Quantity::Pressure);
        let header = format!("Split ring breakdown · {domain_id} (frame {frame_idx})");
        egui::CollapsingHeader::new(RichText::new(header).small().color(t.text_dim))
            .id_salt(("fc_ffs_split_rings", *frame_idx, domain_id.as_str()))
            .default_open(false)
            .show(ui, |ui| {
                egui::Grid::new(("fc_ffs_split_rings_grid", *frame_idx, domain_id.as_str())).striped(true).spacing([10.0, 2.0]).show(ui, |ui| {
                    ui.label(RichText::new("Ring").small().strong().color(t.text_dim));
                    ui.label(RichText::new(format!("K_I,P ({k_unit})")).small().strong().color(t.text_dim));
                    ui.label(RichText::new(format!("K_I,S ({k_unit})")).small().strong().color(t.text_dim));
                    ui.label(RichText::new(format!("T_11,P ({p_unit})")).small().strong().color(t.text_dim));
                    ui.label(RichText::new(format!("T_11,S ({p_unit})")).small().strong().color(t.text_dim));
                    ui.end_row();

                    for sample in rings {
                        let fmt_k = |v: f64| {
                            let scaled = v * k_scale;
                            if scaled.is_finite() { number(scaled) } else { "—".to_string() }
                        };
                        let fmt_p =
                            |v: f64| units.express(Quantity::Pressure, v).ok().filter(|x| x.is_finite()).map_or_else(|| "—".to_string(), number);
                        ui.label(RichText::new(format!("{}", sample.ring)).small().monospace().color(t.text));
                        ui.label(RichText::new(fmt_k(sample.k_i_primary)).small().monospace().color(t.text));
                        ui.label(RichText::new(fmt_k(sample.k_i_secondary)).small().monospace().color(t.text));
                        ui.label(RichText::new(fmt_p(sample.t_11_primary)).small().monospace().color(t.text));
                        ui.label(RichText::new(fmt_p(sample.t_11_secondary)).small().monospace().color(t.text));
                        ui.end_row();
                    }
                });
            });
    }

    ui.add_space(4.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Pos2, Rect, vec2};
    use fieldcraft_model::units::Preset;

    fn collect_texts(shapes: &[egui::epaint::ClippedShape], out: &mut Vec<String>) {
        fn walk(s: &egui::Shape, out: &mut Vec<String>) {
            match s {
                egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
                egui::Shape::Vec(v) => {
                    for child in v {
                        walk(child, out);
                    }
                }
                _ => {}
            }
        }
        for cs in shapes {
            walk(&cs.shape, out);
        }
    }

    fn render_strip(snap: &DiagnosticsSnapshot, units: &DisplaySystem) -> (Vec<String>, f32) {
        let ctx = egui::Context::default();
        let t = Tokens::dark();
        let mut height = 0.0;
        let mut out =
            ctx.run_ui(egui::RawInput { screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(800.0, 300.0))), ..Default::default() }, |ui| {
                let top = ui.cursor().top();
                draw(ui, snap, units, &t);
                height = ui.cursor().top() - top;
            });
        out.textures_delta.clear();
        let mut texts = Vec::new();
        collect_texts(&out.shapes, &mut texts);
        (texts, height)
    }

    #[test]
    fn ffs_diagnostics_absent_wave_b_metadata_adds_zero_height() {
        let snap = DiagnosticsSnapshot { step0: None, split_provenance: None, split_station: None };
        let (texts, height) = render_strip(&snap, &DisplaySystem::new(Preset::MKgS));
        assert!(texts.is_empty(), "expected no rendered text when Wave B metadata is absent, got {texts:?}");
        assert!(height.abs() < f32::EPSILON, "expected zero height, got {height}");
    }

    #[test]
    fn ffs_diagnostics_step0_statuses_and_provenance_render_expected_badges() {
        let units = DisplaySystem::new(Preset::MKgS);
        for (status, expected_substr) in [
            (Step0StatusView::Converged, "Step-0 converged"),
            (Step0StatusView::AlreadyEquilibrated, "Already equilibrated"),
            (Step0StatusView::Skipped, "Step-0 skipped"),
            (Step0StatusView::NotApplicable, ""),
        ] {
            let snap = DiagnosticsSnapshot {
                step0: Some(Step0SummaryView { status, max_peeq: Some(0.012), residual_norm: Some(1e-8), iterations: Some(4) }),
                split_provenance: Some(SplitProvenanceView {
                    primary_override_bcs: vec!["FixP".to_string()],
                    thermal_as_primary: true,
                    secondary_override_loads: vec!["ThermalMoment".to_string()],
                }),
                split_station: None,
            };
            let (texts, height) = render_strip(&snap, &units);
            assert!(height > 0.0);
            let joined = texts.join(" | ");
            if expected_substr.is_empty() {
                assert!(!joined.contains("Step-0") && !joined.contains("Already equilibrated"), "unexpected Step-0 text: {joined}");
            } else {
                assert!(joined.contains(expected_substr), "missing '{expected_substr}' in '{joined}'");
            }
            assert!(joined.contains("Split P/SR"), "missing provenance badge in '{joined}'");
            assert!(joined.contains("thermal_as_primary"), "missing thermal_as_primary in '{joined}'");
            assert!(joined.contains("FixP"), "missing primary_override_bcs in '{joined}'");
            assert!(joined.contains("ThermalMoment"), "missing secondary_override_loads in '{joined}'");
        }
    }

    #[test]
    fn ffs_diagnostics_split_rings_header_formats_correctly() {
        let snap = DiagnosticsSnapshot {
            step0: None,
            split_provenance: None,
            split_station: Some((
                2,
                "D2".to_string(),
                vec![SplitRingSampleView { ring: 2, k_i_primary: 40.0e6, k_i_secondary: 10.0e6, t_11_primary: 120.0e6, t_11_secondary: -30.0e6 }],
            )),
        };
        let (texts, height) = render_strip(&snap, &DisplaySystem::new(Preset::MmTonneS));
        assert!(height > 0.0);
        let joined = texts.join(" | ");
        assert!(joined.contains("Split ring breakdown · D2 (frame 2)"), "unexpected header: {joined}");
    }
}
