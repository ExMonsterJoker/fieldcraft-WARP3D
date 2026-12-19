//! Fork-owned 2D chart helpers for the API 579-1 Fitness-for-Service (FFS) and FAD panels.

use egui::{Align2, Color32, FontId, Pos2, Rect, Stroke, pos2, vec2};
use fieldcraft_engine::ffs::{MatPoint, MatPointStatus, MatReport};
use fieldcraft_engine::results::Quantity;
use fieldcraft_model::DisplaySystem;

use crate::ffs_panel::{AXIS_BOTTOM, AXIS_LEFT, AXIS_RIGHT, AXIS_TOP, k_scale_and_unit};
use crate::results::number;
use crate::theme::Tokens;

const HIT_RADIUS_PX: f32 = 12.0;
const MAX_NICE_TICKS: usize = 64;

/// Lightweight pinned FAD curve snapshot used to draw a muted ghost overlay behind the live FAD curve.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PinnedFadSnapshot {
    pub label: String,
    pub step: String,
    pub trajectory: Vec<(f64, f64)>,
    pub active_point: Option<(f64, f64)>,
    pub reserve_factor: Option<f64>,
    pub acceptable: Option<bool>,
}

/// Renders subtle `nice_ticks` gridlines and monospace axis ticks (`L_r` horizontal, `K_r` vertical)
/// for the API 579 FAD chart.
pub(crate) fn draw_fad_grid(painter: &egui::Painter, rect: Rect, x_max: f64, y_max: f64, map: &dyn Fn(f64, f64) -> Pos2, t: &Tokens) {
    let grid_stroke = Stroke::new(0.75, t.border.gamma_multiply(0.45));
    let mono = FontId::monospace(9.5);

    for tx in nice_ticks(0.0, x_max, 5) {
        let px = map(tx, 0.0).x;
        if tx > 0.0 && tx < x_max {
            painter.line_segment([pos2(px, rect.top()), pos2(px, rect.bottom())], grid_stroke);
        }
        let align = if tx == 0.0 { Align2::LEFT_TOP } else { Align2::CENTER_TOP };
        painter.text(pos2(px, rect.bottom() + 2.0), align, number(tx), mono.clone(), t.text_dim);
    }
    painter.text(pos2(rect.right(), rect.bottom() + 2.0), Align2::RIGHT_TOP, "L_r", mono.clone(), t.text_dim);

    for ty in nice_ticks(0.0, y_max, 5) {
        let py = map(0.0, ty).y;
        if ty > 0.0 && ty < y_max {
            painter.line_segment([pos2(rect.left(), py), pos2(rect.right(), py)], grid_stroke);
        }
        let align = if ty == 0.0 { Align2::RIGHT_BOTTOM } else { Align2::RIGHT_CENTER };
        painter.text(pos2(rect.left() - 4.0, py), align, number(ty), mono.clone(), t.text_dim);
    }
    painter.text(pos2(rect.left() - 4.0, rect.top() - 2.0), Align2::RIGHT_BOTTOM, "K_r", mono, t.text_dim);
}

/// Draws a pinned FAD trajectory as a muted dashed line with a translucent active marker behind the live curve.
pub(crate) fn draw_pinned_fad_overlay(painter: &egui::Painter, pinned: &PinnedFadSnapshot, map: &dyn Fn(f64, f64) -> Pos2, t: &Tokens) {
    let ghost_color = t.text_dim.gamma_multiply(0.55);
    let pts: Vec<Pos2> = pinned.trajectory.iter().filter(|(lr, kr)| lr.is_finite() && kr.is_finite()).map(|&(lr, kr)| map(lr, kr)).collect();
    if pts.len() >= 2 {
        painter.add(egui::Shape::dashed_line(&pts, Stroke::new(1.5, ghost_color), 5.0, 4.0));
    }
    for &p in &pts {
        painter.circle_filled(p, 2.5, ghost_color);
    }
    if let Some((lr, kr)) = pinned.active_point
        && lr.is_finite()
        && kr.is_finite()
    {
        let p = map(lr, kr);
        painter.circle_filled(p, 4.5, ghost_color);
        painter.circle_stroke(p, 6.5, Stroke::new(1.5, ghost_color));
    }
}

/// Computes rounded 1/2/5 × 10^n tick values within `[min, max]`, bounded by [`MAX_NICE_TICKS`].
pub(crate) fn nice_ticks(min: f64, max: f64, target_count: usize) -> Vec<f64> {
    if target_count == 0 || !min.is_finite() || !max.is_finite() || min >= max {
        return Vec::new();
    }
    let span = max - min;
    let raw_step = span / (target_count as f64);
    if !raw_step.is_finite() || raw_step <= 0.0 {
        return Vec::new();
    }
    let exp = raw_step.log10().floor();
    let mag = 10.0_f64.powf(exp);
    let norm = raw_step / mag;
    let nice_mult = if norm <= 1.5 {
        1.0
    } else if norm <= 3.0 {
        2.0
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    let step = nice_mult * mag;
    if !step.is_finite() || step <= 0.0 {
        return Vec::new();
    }

    let eps = step * 1e-9;
    let start_k = ((min - eps) / step).ceil() as i64;
    let mut ticks = Vec::new();
    for i in 0..MAX_NICE_TICKS {
        let v = (start_k + i as i64) as f64 * step;
        if v > max + eps {
            break;
        }
        if v >= min - eps {
            ticks.push(if v.abs() < eps { 0.0 } else { v });
        }
    }
    ticks
}

/// Renders a fixed-height empty chart box with centered dim message text so unevaluated or
/// unavailable chart states preserve identical vertical layout height.
pub(crate) fn draw_empty_chart_box(ui: &mut egui::Ui, total_height: f32, message: &str, t: &Tokens) {
    let h = if total_height.is_finite() { total_height.max(AXIS_TOP + AXIS_BOTTOM + 20.0) } else { 168.0 };
    let (outer, _) = ui.allocate_exact_size(vec2(ui.available_width().max(120.0), h), egui::Sense::hover());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    if rect.width() > 16.0 && rect.height() > 12.0 {
        let wrap_w = (rect.width() - 16.0).max(40.0);
        let galley = painter.layout(message.to_string(), FontId::proportional(11.0), t.text_dim, wrap_w);
        let pos = pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5);
        painter.galley(pos, galley, Color32::TRANSPARENT);
    }
}

/// Renders the 2D API 579-1 Annex 9J MAT/MPT allowable-envelope plot.
///
/// Unit-conversion contract: `Session::execute` already converts `MatReport` fields (`mat_k`,
/// `temp_k`, `k_mat_pa_sqrt_m`, `p_allow_pa`) into display units before deserialization; this
/// function reads those values verbatim and pairs them with `units.symbol(...)` /
/// `k_scale_and_unit(units).1` without calling `units.express(...)`.
pub(crate) fn draw_mat_mpt_chart(ui: &mut egui::Ui, report: &MatReport, units: &DisplaySystem, chart_height: f32, t: &Tokens) {
    let plot_h = if chart_height.is_finite() { chart_height.clamp(220.0, 360.0) } else { 220.0 };
    if report.points.is_empty() {
        draw_empty_chart_box(ui, plot_h + AXIS_BOTTOM, "No MAT/MPT sweep points.", t);
        return;
    }

    let mut sorted: Vec<_> = report.points.iter().filter(|p| p.temp_k.is_finite()).collect();
    if sorted.is_empty() {
        draw_empty_chart_box(ui, plot_h + AXIS_BOTTOM, "No finite MAT/MPT sweep points.", t);
        return;
    }
    sorted.sort_by(|a, b| a.temp_k.total_cmp(&b.temp_k));

    let temp_unit = units.symbol(Quantity::Temperature);
    let p_unit = units.symbol(Quantity::Pressure);
    let (_, k_unit) = k_scale_and_unit(units);

    let use_p_allow = sorted.iter().any(|p| p.p_allow_pa.is_some());
    let y_title = if use_p_allow { format!("P_allow [{p_unit}]") } else { "λ_max".to_string() };

    let mapped_y: Vec<Option<f64>> = sorted
        .iter()
        .map(|pt| match pt.status {
            MatPointStatus::Converged | MatPointStatus::LimitLoadGoverned => {
                let raw = if use_p_allow { pt.p_allow_pa } else { pt.max_load_factor };
                raw.filter(|v| v.is_finite())
            }
            MatPointStatus::SecondaryFractureAtZeroLoad => Some(0.0),
            MatPointStatus::DidNotConverge => None,
        })
        .collect();

    let (mut x_min, mut x_max) = sorted.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), p| (a.min(p.temp_k), b.max(p.temp_k)));
    if !(x_min < x_max) {
        x_min -= 1.0;
        x_max += 1.0;
    }
    let max_y = mapped_y.iter().flatten().copied().fold(0.0_f64, f64::max);
    let y_min = 0.0_f64;
    let y_max = (max_y * 1.1).max(1.0);

    let (outer, response) = ui.allocate_exact_size(vec2(ui.available_width().max(140.0), plot_h + AXIS_BOTTOM), egui::Sense::hover());
    let rect = Rect::from_min_max(outer.min + vec2(AXIS_LEFT, AXIS_TOP), outer.max - vec2(AXIS_RIGHT, AXIS_BOTTOM));
    if rect.width() <= 1.0 || rect.height() <= 1.0 {
        return;
    }

    let painter = ui.painter_at(outer);
    painter.rect_filled(rect, 3.0, t.field);
    painter.rect_stroke(rect, 3.0, Stroke::new(1.0, t.border), egui::StrokeKind::Inside);

    let map_x = |x: f64| -> f32 {
        let tx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
        rect.left() + tx * rect.width()
    };
    let map_y = |y: f64| -> f32 {
        let ty = ((y - y_min) / (y_max - y_min)).clamp(0.0, 1.0) as f32;
        rect.bottom() - ty * rect.height()
    };
    let map = |x: f64, y: f64| -> Pos2 { pos2(map_x(x), map_y(y)) };

    // Subtle gridlines and monospace axis ticks.
    let mono = FontId::monospace(10.0);
    let grid_stroke = Stroke::new(1.0, t.border.gamma_multiply(0.35));
    for tick in nice_ticks(y_min, y_max, 5) {
        let py = map_y(tick);
        painter.line_segment([pos2(rect.left(), py), pos2(rect.right(), py)], grid_stroke);
        painter.text(pos2(rect.left() - 4.0, py), Align2::RIGHT_CENTER, number(tick), mono.clone(), t.text_dim);
    }
    for tick in nice_ticks(x_min, x_max, 5) {
        let px = map_x(tick);
        painter.line_segment([pos2(px, rect.top()), pos2(px, rect.bottom())], grid_stroke);
        let align = if px < rect.left() + 18.0 {
            Align2::LEFT_TOP
        } else if px > rect.right() - 18.0 {
            Align2::RIGHT_TOP
        } else {
            Align2::CENTER_TOP
        };
        painter.text(pos2(px, rect.bottom() + 2.0), align, number(tick), mono.clone(), t.text_dim);
    }
    painter.text(pos2(rect.left() + 4.0, rect.top() + 2.0), Align2::LEFT_TOP, y_title, FontId::proportional(10.0), t.text_dim);
    painter.text(
        pos2(rect.right() - 4.0, rect.bottom() - 2.0),
        Align2::RIGHT_BOTTOM,
        format!("T [{temp_unit}]"),
        FontId::proportional(10.0),
        t.text_dim,
    );

    let mat_val = report.mat_k.filter(|m| m.is_finite());

    // Single-pass unacceptable-zone shading (T < MAT band + y > curve clipped to T >= MAT).
    let bad_fill = t.error.gamma_multiply(0.12);
    if let Some(mat) = mat_val {
        if mat > x_max {
            painter.rect_filled(rect, 0.0, bad_fill);
        } else if mat >= x_min {
            let band = Rect::from_min_max(rect.min, pos2(map_x(mat), rect.bottom()));
            painter.rect_filled(band, 0.0, bad_fill);
        }
    }

    let clip_x = mat_val.unwrap_or(f64::NEG_INFINITY);
    let mut shade_mesh = egui::epaint::Mesh::default();
    for pair in sorted.iter().zip(mapped_y.iter()).collect::<Vec<_>>().windows(2) {
        let (Some(&(p0, Some(y0))), Some(&(p1, Some(y1)))) = (pair.first(), pair.get(1)) else { continue };
        let (x0, x1) = (p0.temp_k, p1.temp_k);
        if x1 <= clip_x || x1 <= x0 {
            continue;
        }
        let (cx0, cy0) = if x0 < clip_x {
            let frac = (clip_x - x0) / (x1 - x0);
            (clip_x, y0 + frac * (y1 - y0))
        } else {
            (x0, *y0)
        };
        let b0 = map(cx0, cy0);
        let t0 = pos2(b0.x, rect.top());
        let t1 = pos2(map_x(x1), rect.top());
        let b1 = map(x1, *y1);
        let base = shade_mesh.vertices.len() as u32;
        for pt in [b0, t0, t1, b1] {
            shade_mesh.vertices.push(egui::epaint::Vertex { pos: pt, uv: egui::epaint::WHITE_UV, color: bad_fill });
        }
        shade_mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    if !shade_mesh.is_empty() {
        painter.add(egui::Shape::mesh(shade_mesh));
    }

    // Vertical MAT threshold line (only when within [x_min, x_max]).
    if let Some(mat) = mat_val
        && (x_min..=x_max).contains(&mat)
    {
        let mx = map_x(mat);
        painter.line_segment([pos2(mx, rect.top()), pos2(mx, rect.bottom())], Stroke::new(1.5, t.warm));
        let (label_x, label_align) = if mx > rect.right() - 32.0 { (mx - 3.0, Align2::RIGHT_TOP) } else { (mx + 3.0, Align2::LEFT_TOP) };
        let label_y = if mx < rect.left() + 84.0 { rect.top() + 14.0 } else { rect.top() + 2.0 };
        painter.text(pos2(label_x, label_y), label_align, "MAT", FontId::proportional(10.0), t.warm);
    }

    // Contiguous polyline runs (DidNotConverge breaks the curve).
    let mut run: Vec<Pos2> = Vec::new();
    for (pt, my) in sorted.iter().zip(mapped_y.iter()) {
        if let Some(y) = my {
            run.push(map(pt.temp_k, *y));
        } else if run.len() >= 2 {
            painter.add(egui::Shape::line(std::mem::take(&mut run), Stroke::new(2.0, t.accent)));
        } else {
            run.clear();
        }
    }
    if run.len() >= 2 {
        painter.add(egui::Shape::line(run, Stroke::new(2.0, t.accent)));
    }

    // Per-status markers.
    let mut screen_pts: Vec<(Pos2, &MatPoint)> = Vec::with_capacity(sorted.len());
    for (pt, my) in sorted.iter().zip(mapped_y.iter()) {
        let (pos, color, radius) = match (pt.status, my) {
            (MatPointStatus::Converged, Some(y)) => (map(pt.temp_k, *y), t.accent, 3.5),
            (MatPointStatus::LimitLoadGoverned, Some(y)) => (map(pt.temp_k, *y), t.ok, 3.5),
            (MatPointStatus::SecondaryFractureAtZeroLoad, _) => (map(pt.temp_k, 0.0), t.error, 4.0),
            (MatPointStatus::DidNotConverge, _) => (map(pt.temp_k, 0.0), t.warm, 3.5),
            (_, None) => (map(pt.temp_k, 0.0), t.warm, 3.5),
        };
        painter.circle(pos, radius, color, Stroke::new(1.0, t.overlay_text));
        screen_pts.push((pos, pt));
    }

    // All-DidNotConverge note.
    if mapped_y.iter().all(Option::is_none) {
        let galley = painter.layout(
            "No converged MAT/MPT points in this sweep.".to_string(),
            FontId::proportional(11.0),
            t.text_dim,
            (rect.width() - 16.0).max(40.0),
        );
        let pos = pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5);
        painter.galley(pos, galley, Color32::TRANSPARENT);
    }

    // Hover tooltip.
    if let Some(ptr) = response.hover_pos().filter(|p| rect.contains(*p)) {
        let nearest = screen_pts
            .iter()
            .filter_map(|&(pos, pt)| {
                let d = ptr.distance(pos);
                (d <= HIT_RADIUS_PX).then_some((pt, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(pt, _)| pt);
        if let Some(pt) = nearest {
            let status_txt = match pt.status {
                MatPointStatus::Converged => "Converged",
                MatPointStatus::LimitLoadGoverned => "Limit load",
                MatPointStatus::SecondaryFractureAtZeroLoad => "Sec. fracture (λ=0)",
                MatPointStatus::DidNotConverge => "Did not converge",
            };
            let lam_txt = pt.max_load_factor.map_or_else(|| "—".to_string(), number);
            let p_txt = pt.p_allow_pa.map_or_else(|| "—".to_string(), |p| format!("{} {p_unit}", number(p)));
            let tip = format!(
                "T = {} {temp_unit}\nK_mat = {} {k_unit}\nλ_max = {lam_txt} · P_allow = {p_txt}\n{status_txt}",
                number(pt.temp_k),
                number(pt.k_mat_pa_sqrt_m)
            );
            response.on_hover_text(tip);
        }
    }
}
